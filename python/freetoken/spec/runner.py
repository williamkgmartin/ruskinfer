# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""SpecRunner: the target side of speculative decoding and the order of one step; the Proposer it holds is the draft side."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, List

import torch

from freetoken.engine.sample import make_device_tensor
from freetoken.engine.spec_protocol import SpecForwardOutput

from .proposer import DraftContext, Proposer, SpecProposal
from .rejection import reject, reject_with_draft_probs

# A draft is verified only if it and all before it are right with at least this probability, by the draft model's own estimate.
# Each verified row makes a step longer, mostly by the experts it needs that are not on the GPU. 0 verifies every draft.
_MIN_CONFIDENCE = float(os.getenv("FREETOKEN_SPEC_MIN_CONFIDENCE", "0.3"))

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import SlotStateSpec


def proposer_class(config) -> type[Proposer]:
    from freetoken.models.register import _load_attr
    from freetoken.spec import DRAFT_PROPOSERS, PROPOSERS

    algorithm = config.speculative_algorithm
    if algorithm == "mtp":
        # a family's draft method picks the proposer behind the mtp CLI name; one with no draft of the
        # right method falls through to MTPProposer, whose adjust_config refuses draft-less families
        drafts = dict(config.model_spec.spec_drafts)
        for method, ref in DRAFT_PROPOSERS.items():
            if method in drafts:
                return _load_attr(*ref.split(":"))
    module, attr = PROPOSERS[algorithm].split(":")
    return _load_attr(module, attr)


class SpecRunner:
    """Implements engine.spec_protocol.SpecRuntime; the engine loads it by name and never imports freetoken.spec."""

    def __init__(self, config, engine) -> None:
        self.config = config
        self.device = engine.device
        self.k = config.speculative_num_steps
        self.proposer = proposer_class(config)(config, engine.model)
        self.radix_lookahead = self.proposer.radix_lookahead
        self.engine = None
        # the step's drafts, from propose_into to the verify_step of the same batch
        self._proposal: SpecProposal | None = None
        self._live: torch.Tensor | None = None  # [bs] how many of them the verify looks at; None for all
        self._live_rows: torch.Tensor | None = None  # the same per row of the verify batch, read by its graph

    @classmethod
    def adjust_config(cls, config, override) -> None:
        proposer_cls = proposer_class(config)
        proposer_cls.adjust_config(config, override)
        default_k, max_k = proposer_cls.num_steps(config)
        if config.speculative_num_steps == 0:
            override("speculative_num_steps", default_k)
        if not 1 <= config.speculative_num_steps <= max_k:
            raise ValueError(
                f"--speculative-num-steps must be in [1, {max_k}] for "
                f"{config.speculative_algorithm}, got {config.speculative_num_steps}"
            )

    @classmethod
    def prepare_target(cls, config, model) -> None:
        proposer_class(config).prepare_target(config, model)

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        return proposer_class(config).budget(config)

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        return proposer_class(config).slot_states(config)

    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        return proposer_class(config).target_may_be_windowed(config)

    def attach(self, engine) -> None:
        """Second construction phase, after the pools and before graph capture."""
        self.engine = engine
        self._host = torch.zeros(self.config.max_running_req + 1, self.k + 2, dtype=torch.int64, pin_memory=True)
        cache = engine.moe_offload_cache
        self._live_rows = None
        # with every expert on the GPU a row costs next to nothing
        if _MIN_CONFIDENCE > 0 and self.proposer.gives_confidence and cache is not None and (
            cache.cache_size < cache.num_layers * cache.num_experts
        ):
            config = self.config
            reqs = max(config.max_running_req + 1, config.cuda_graph_max_bs or 0, *(config.cuda_graph_bs or []))
            self._live_rows = torch.ones(reqs * (self.k + 1), dtype=torch.bool, device=self.device)
            cache.live_rows = self._live_rows
        self.proposer.with_confidence = self._live_rows is not None
        pool = engine.linear_state_pool
        states = {s.name: pool.slot_state(s.name) for s in self.config.spec_slot_states} if pool is not None else {}
        self.proposer.attach(DraftContext(
            page_table=engine.page_table, num_pages=engine.num_pages, device=engine.device,
            stream=engine.stream, dummy_req=engine.dummy_req, slot_states=states, kv_cache=engine.kv_cache,
        ))

    def detach(self, *, keep_kv: bool) -> None:
        self.proposer.detach(keep_kv=keep_kv)

    def capture_graphs(self, bs_list: List[int], pool) -> None:
        self.proposer.capture_graphs(bs_list, pool)

    def feature_sink(self, batch: Batch) -> FeatureSink | None:
        return self.proposer.feature_sink(batch)

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        self.proposer.on_prefill(batch, next_tokens_gpu)

    def propose_into(self, reqs: List[Req], token_pool: torch.Tensor) -> None:
        """Draft k tokens per request into token_pool after its pending token at cached_len."""
        rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, self.device)
        cols = make_device_tensor([r.cached_len for r in reqs], torch.int64, self.device)
        proposal = self.proposer.propose(reqs, rows, token_pool[rows, cols])
        drafts, self._live = proposal.draft_token_ids, None
        if self._live_rows is None or proposal.confidence is None:
            drafts = self.engine.agree_tokens(drafts)
        else:
            live = (proposal.confidence.cumprod(dim=1) >= _MIN_CONFIDENCE).sum(dim=1, keepdim=True)
            agreed = self.engine.agree_tokens(torch.cat([drafts, live], dim=1))
            drafts, self._live = agreed[:, :-1], agreed[:, -1]
            # row j reads the pending token and j drafts; rows of padding requests are dead but for their first
            per_req = self._live_rows.view(-1, self.k + 1)
            per_req[:, 1:] = False
            per_req[: len(reqs)] = torch.arange(self.k + 1, device=self.device) <= agreed[:, -1:]
        self._proposal = proposal._replace(draft_token_ids=drafts)
        cols = cols.unsqueeze(1) + 1 + torch.arange(self.k, device=self.device)
        token_pool[rows.unsqueeze(1), cols] = self._proposal.draft_token_ids.to(token_pool.dtype)

    def verify_step(self, batch: Batch, sample_args: BatchSamplingArgs) -> SpecForwardOutput:
        engine = self.engine
        bs, width = batch.size, self.k + 1
        # each request's rows read its pending token then its drafts
        drafts = batch.input_ids[: bs * width].view(bs, width)[:, 1:].to(torch.int64)
        batch.features = self.feature_sink(batch)
        logits = engine.forward_logits(batch)[: bs * width]
        proposal, self._proposal = self._proposal, None
        if proposal.draft_support_probs is not None:
            assert self._live is None, "sampled drafts have no confidence gate"
            out, emitted = reject_with_draft_probs(
                logits, drafts, proposal.draft_support_ids, proposal.draft_support_probs, sample_args, engine.sampler,
            )
        else:
            out, emitted = reject(logits, drafts, sample_args, engine.sampler)
            if self._live is not None:
                # the first row not verified is past the last live one, whose own token is the target's
                emitted = torch.minimum(emitted, self._live)
        verdict = engine.agree_tokens(torch.cat([out, emitted.unsqueeze(1)], dim=1))
        out, emitted = verdict[:, :width], verdict[:, width]
        host = self._host[:bs]
        host.copy_(verdict, non_blocking=True)
        logprobs = engine.sampler.token_logprobs(logits, sample_args, out.flatten(), width)
        copy_done = torch.cuda.Event()
        copy_done.record(engine.stream)
        # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
        self.proposer.post_verify(batch, out, emitted)
        return SpecForwardOutput(out, host[:, :width], copy_done, host[:, width], logprobs)

    def release(self, req: Req) -> None:
        self.proposer.release(req)
