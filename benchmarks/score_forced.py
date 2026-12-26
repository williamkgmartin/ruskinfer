"""Score fixed tokens through RuskInfer's real decode path and save every full distribution.

Same protocol and file format as ``llama-perplexity --kl-divergence-base`` and ``rustingstrata perplexity --kld-base``:
chunks of n_ctx tokens, each from an empty context, scored over the second half. The first half is prefilled and the
rest is decoded one token at a time: each sampled token is replaced by the text's next one. That is what makes the
decode-only approximations (``--preset fast``) visible; scoring through prefill would miss them.

    python benchmarks/score_forced.py MODEL.gguf --tokens base.bin --out ruskinfer.bin [--preset fast] [serve flags...]

``--tokens`` is any file in that format; only its tokens are read, so all engines score the same ones. With ``--mtp``
the verify step is forced too: a draft counts as accepted when it equals the text, and the rows the step would commit
are saved. Without ``--mtp`` speculative decoding is off, while ``ruskin-serve`` turns it on by itself when it can.
Only the KV state is new for each chunk: the experts on the GPU stay, as in a running server, so with ``--preset fast`` a
chunk depends on those before it, and runs are comparable only over the same chunks. ``--check`` also asks for the API's logprobs and compares them with the saved distributions.
"""

from __future__ import annotations

import argparse
import dataclasses
import multiprocessing
import os
import pickle
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MAGIC = b"_logits_"


def read_tokens(path: str) -> tuple[int, np.ndarray]:
    """(n_vocab, tokens [chunks, n_ctx])"""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise SystemExit(f"{path} is not a llama-perplexity logits file")
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
        return n_vocab, np.fromfile(f, dtype="<i4", count=n_ctx * n_chunk).reshape(n_chunk, n_ctx)


def pack_row(logits, n_vocab: int):
    """One row as llama.cpp stores it: scale and minimum log-prob (f32), then u16 steps; a 16-nat range below the top."""
    import torch

    if logits.shape[-1] != n_vocab:
        raise RuntimeError(f"the model has {logits.shape[-1]} logits, the token file is for a vocabulary of {n_vocab}")
    x = logits.float()
    top = x.max()
    low = torch.maximum(x.min(), top - 16)
    log_sum = torch.logsumexp(x - top, 0)
    scale = (top - low) / 65535.0
    steps = ((x - low) / scale).clamp_(min=0).round_().to(torch.int32) if scale > 0 else torch.zeros_like(x, dtype=torch.int32)
    return torch.stack([scale, low - top - log_sum]).cpu().numpy(), steps.cpu().numpy().astype("<u2")


def _plan(model: str, preset: str, mtp: bool, max_seq_len: int | None, extra: list[str]):
    """What ``ruskin-serve`` would run: its summary, environment and pickled server config."""
    from freetoken.ruskin_serve import detect_serve_hardware, inspect_model_for_serve, plan_serve

    from freetoken.server.args import parse_args

    plan = plan_serve(model, detect_serve_hardware(), inspect_model_for_serve(model), preset=preset, mtp=mtp,
                      max_seq_len=max_seq_len, extra_args=extra)
    os.environ.update({k: v for k, v in plan.env.items() if k not in os.environ})
    return plan.summary, plan.env, pickle.dumps(parse_args(plan.args)[0])


def _apply(env: dict[str, str], config: bytes):
    """Set the plan's environment, then unpickle its config. In that order: unpickling imports the engine's modules, which
    read their settings (``fast``'s expert bias among them) at import."""
    if "freetoken" in sys.modules:
        raise RuntimeError("freetoken was imported before the plan's environment was set")
    for k, v in env.items():
        os.environ.setdefault(k, v)
    return pickle.loads(config)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=None)
    ap.add_argument("--preset", default="standard", choices=["standard", "fast"])
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    ns, extra = ap.parse_known_args()
    # ruskin-serve acts on these before it parses the server's flags, so passed through they would mean something else
    for flag in ("--lora", "--gpu", "--mmproj"):
        if any(a.split("=")[0] == flag for a in extra):
            ap.error(f"{flag} is not supported")

    # in a child: probing the GPU initializes CUDA, and the engine wants a process where it is not
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        summary, env, config = pool.submit(_plan, ns.model, ns.preset, ns.mtp, ns.max_seq_len, extra).result()
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # as ruskin-serve sets it
    config = _apply(env, config)
    print(summary, flush=True)
    if ns.mtp and config.speculative_algorithm is None:
        raise SystemExit("--mtp: this model or GPU gets no speculative decoding")

    import torch
    from freetoken.core import SamplingParams
    from freetoken.llm.llm import LLM
    from freetoken.scheduler import Scheduler
    from freetoken.scheduler.prefill import ChunkedReq
    from freetoken.spec import runner as spec_runner

    class ForcedLLM(LLM):
        def __init__(self, config):
            Scheduler.__init__(self, config)
            self.pending_requests, self.status_map, self.counter, self._mm_processor = [], {}, 0, None
            self.targets, self.rows, self.step, self.api_logprobs = [], [], 0, []
            self.on_row = None
            forward, sample = self.engine.forward_batch, self.engine.sampler.sample
            self._batch = None

            def forward_batch(batch, args):
                self._batch = batch
                return forward(batch, args)

            def forced(logits, args):
                if self._batch is None or isinstance(self._batch.reqs[0], ChunkedReq):
                    return sample(logits, args)  # warm-up, or a prompt chunk before the last
                if len(self._batch.reqs) != 1:
                    raise RuntimeError("one request at a time")
                if self.step == len(self.targets):  # overlap scheduling launches one step past the end
                    return sample(logits, args)
                self.on_row(pack_row(logits[0], self.n_vocab))
                self.step += 1
                return torch.tensor([self.targets[self.step - 1]], device=logits.device)

            def forced_verify(logits, drafts, *_):
                if len(drafts) != 1:
                    raise RuntimeError("one request at a time")
                k = drafts.shape[1]
                want = self.targets[self.step : self.step + k + 1]
                emitted = 0
                while emitted < min(k, len(want) - 1) and int(drafts[0, emitted]) == want[emitted]:
                    emitted += 1
                for j in range(emitted + 1):
                    self.on_row(pack_row(logits[j], self.n_vocab))
                self.step += emitted + 1
                self.accepted, self.drafted = self.accepted + emitted, self.drafted + k
                out = torch.tensor([want + [0] * (k + 1 - len(want))], device=logits.device)
                return out, torch.tensor([emitted], device=logits.device)

            self.accepted = self.drafted = 0
            self.engine.forward_batch, self.engine.sampler.sample = forward_batch, forced
            spec_runner.reject = spec_runner.reject_with_draft_probs = forced_verify

        def offline_send_result(self, reply):
            for msg in reply:
                self.api_logprobs += getattr(msg, "logprobs", None) or []
            super().offline_send_result(reply)

        def score(self, tokens: list[int], first: int, write):
            """Pass each row to ``write`` as it is scored; keep them (0.5 MB each) only for ``--check``."""
            count = 0

            def on_row(row):
                nonlocal count
                write(row, self.targets[count])
                count += 1
                if ns.check:
                    self.rows.append(row)

            self.on_row = on_row
            self.targets, self.rows, self.step, self.api_logprobs = tokens[first + 1 :], [], 0, []
            self.generate([tokens[: first + 1]], SamplingParams(
                max_tokens=len(self.targets), ignore_eos=True, logprobs=5 if ns.check else None))
            if count != len(self.targets):
                raise RuntimeError(f"scored {count} of {len(self.targets)} positions")
            return self.rows

    n_vocab, tokens = read_tokens(ns.tokens)
    tokens = tokens[: ns.chunks]
    n_chunk, n_ctx = tokens.shape
    first = n_ctx // 2
    pad = n_vocab % 2  # rows are padded to an even number of u16
    config = dataclasses.replace(config, offline_mode=True)
    if config.max_seq_len_override is not None and config.max_seq_len_override < n_ctx:
        raise SystemExit(f"--max-seq-len must be at least {n_ctx}")
    from freetoken.layers import moe

    print(f"expert cache bias {moe._MOE_CACHE_BIAS}", flush=True)
    with torch.inference_mode():
        llm = ForcedLLM(config)
        llm.n_vocab = n_vocab
        nll = checked = worst = 0.0
        start = time.time()
        with open(ns.out, "wb") as f:
            f.write(MAGIC + struct.pack("<Iii", n_ctx, n_vocab, n_chunk))
            tokens.astype("<i4").tofile(f)

            def write(row, target):
                nonlocal nll
                head, steps = row
                f.write(head.astype("<f4").tobytes() + steps.tobytes() + b"\0\0" * pad)
                nll -= float(head[0]) * int(steps[target]) + float(head[1])

            for c, chunk in enumerate(tokens.tolist()):
                rows = llm.score(chunk, first, write)
                if ns.check:
                    for (head, steps), (token, lp, top) in zip(rows, llm.api_logprobs, strict=True):
                        for i, p in [(token, lp), *top]:
                            if steps[i] > 0:  # not clamped at the 16-nat floor
                                worst = max(worst, abs(float(head[0]) * int(steps[i]) + float(head[1]) - p))
                                checked += 1
                done = (c + 1) * (n_ctx - 1 - first)
                print(f"chunk {c + 1}/{n_chunk}  ppl {np.exp(nll / done):.4f}  {time.time() - start:.0f}s", flush=True)
        if llm.drafted:
            print(f"drafts equal to the text: {llm.accepted} of {llm.drafted}")
        if ns.check:
            print(f"API logprobs: {int(checked)} values, largest difference {worst:.2e}")
        llm.shutdown()


if __name__ == "__main__":
    main()
