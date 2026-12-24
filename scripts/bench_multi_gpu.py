#!/usr/bin/env python3
"""Compare one GPU against split experts and split layers on this machine.

    python scripts/bench_multi_gpu.py MODEL.gguf                  # every configuration
    python scripts/bench_multi_gpu.py MODEL.gguf --only one,ep    # a subset
    python scripts/bench_multi_gpu.py MODEL.gguf --vram-gb 8      # give each GPU the budget of an 8 GB card
    python scripts/bench_multi_gpu.py MODEL.gguf --vram-gb 8,16   # GPU 0 gets 8 GB, GPU 1 gets 16 GB or all it has
    python scripts/bench_multi_gpu.py MODEL.gguf -- --lora a.gguf # pass more ruskin-serve flags to every configuration

Each configuration is served by ruskin-serve and gets the same prompts: one unmeasured warm-up, then REPEATS measured
requests per prompt length, each with its own opening so the prefix cache never helps. Results print as a table and are
written to --out after every configuration, so an interrupted session keeps what it has.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

TOPICS = [
    "tidal power stations", "medieval bookbinding", "the TCP congestion window", "sourdough fermentation", "orbital resonance",
    "coral reef restoration", "the 1815 eruption of Tambora", "compiler register allocation", "violin varnish", "groundwater salinity",
]


def configs(n: int) -> dict[str, tuple[str, list[str], dict[str, str]]]:
    """name -> (label, engine flags, environment); the parallel ones use n GPUs."""
    ep, pp = ["--expert-parallel-size", str(n)], ["--pipeline-parallel-size", str(n)]
    stats = ["--moe-collect-stats"]
    return {
        "one": ("1 GPU", ["--no-mtp", *stats], {}),
        "ep": (f"{n} GPUs, split experts", ["--no-mtp", *ep, *stats], {}),
        "pp": (f"{n} GPUs, split layers", ["--no-mtp", *pp, *stats], {}),
        "one-mtp": ("1 GPU, speculative", ["--mtp", *stats], {}),
        "ep-mtp": (f"{n} GPUs, split experts, speculative", ["--mtp", *ep, *stats], {}),
        "ep-hybrid": (f"{n} GPUs, split experts, CPU helps", ["--no-mtp", *ep, "--moe-strategy", "hybrid", *stats], {}),
        # explains the ep numbers; its throughput means nothing because it runs without CUDA graphs
        "ep-timing": (
            f"{n} GPUs, split experts, exchange timing (ignore speed)",
            ["--no-mtp", *ep, "--cuda-graph-max-bs", "0", "--decode-log-interval", "20"], {"FREETOKEN_PEER_TIMING": "1"},
        ),
    }


def prompt(tag: str, words: int) -> str:
    """A prompt of about ``words`` words that shares no prefix with one of another ``tag``."""
    topics = [TOPICS[(i * 7 + len(tag)) % len(TOPICS)] for i in range(max(1, words // 14))]
    notes = " ".join(f"Note {tag}-{i}: a reader asked how {t} relates to entry {i * 37 % 101}." for i, t in enumerate(topics))
    return f"[{tag}] {notes}\n\nWrite a detailed essay about {topics[0]}, then one about {topics[-1]}.\n\n"


def request(port: int, path: str, body: dict | None = None, timeout: float = 900) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gpu_memory(field: str = "used") -> list[int]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu=memory.{field}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


class PeakMemory:
    """Highest memory.used of every GPU, sampled every 100 ms while the block runs."""

    def __enter__(self):
        self.peak = gpu_memory()
        self._proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self) -> None:
        for line in self._proc.stdout:
            try:
                i, used = map(int, line.split(","))
            except ValueError:
                continue
            self.peak[i] = max(self.peak[i], used)

    def __exit__(self, *exc) -> None:
        self._proc.terminate()
        self._thread.join(5)


# Holds all but `cap` MiB of one GPU: what is left is a hard limit for every other process, contexts included.
BALLAST = """
import subprocess, sys, torch
gpu, cap = int(sys.argv[1]), int(sys.argv[2])
def query():
    q = ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
    return map(int, subprocess.run(q, capture_output=True, text=True).stdout.split(","))
hold = [torch.empty(1 << 20, dtype=torch.uint8, device=f"cuda:{gpu}")]
while (need := (lambda u, t: t - cap - u)(*query())) > 0:
    hold.append(torch.empty(max(need, 2) << 20, dtype=torch.uint8, device=f"cuda:{gpu}"))
print(next(iter(query())), flush=True)
sys.stdin.read()
"""


class Ballast:
    """Turns GPU i into one of ``caps_mib[i]`` by occupying the rest; exceeding it is a real out-of-memory error.

    It shows what fits and what gets offloaded, not the speed of a real card of that size."""

    def __init__(self, caps_mib: list[int]):
        self.procs = [
            subprocess.Popen([sys.executable, "-c", BALLAST, str(i), str(cap)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            for i, cap in enumerate(caps_mib)
        ]
        self.held = [int(p.stdout.readline()) for p in self.procs]

    def close(self) -> None:
        for p in self.procs:
            p.stdin.close()
            p.wait(30)


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    time.sleep(3)  # the driver frees the memory a moment after the processes are gone


def run(name: str, flags: list[str], env: dict[str, str], ns, log_dir: Path, held: list[int]) -> dict:
    log_path = log_dir / f"{name}.log"
    cmd = [sys.executable, "-m", "freetoken.ruskin_serve", ns.model, "--port", str(ns.port), "--max-seq-len", str(ns.max_seq_len), *flags, *ns.serve_args]
    trace = {"FREETOKEN_STEP_TRACE": str(log_dir / name)} if ns.trace else {}
    result: dict = {"command": cmd[1:], "log": str(log_path)}
    memory = PeakMemory().__enter__()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **trace, **env}, start_new_session=True)
    try:
        start = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"the server exited with code {proc.returncode}")
            if time.time() - start > ns.load_timeout:
                raise RuntimeError(f"the server was not ready after {ns.load_timeout} s")
            try:
                if request(ns.port, "/health", timeout=3).get("status") in ("ok", "ready", "healthy"):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        result["load_s"] = round(time.time() - start, 1)
        # an n-gram table served from the page cache is still being read in: wait, or the disk decides the first results
        while "buffered" in (text := log_path.read_text(errors="replace")) and "in the page cache after" not in text and time.time() - start < ns.load_timeout:
            time.sleep(1)

        def ask(tag: str, words: int, tokens: int) -> dict:
            r = request(ns.port, "/v1/completions", {"model": "m", "prompt": prompt(tag, words), "max_tokens": tokens, "temperature": 0})
            return {**(r.get("timings") or {}), "text": r["choices"][0]["text"]}

        ask("warmup", ns.prompt_words[0], ns.tokens)
        result["runs"] = {
            str(words): [ask(f"run{i}w{words}", words, ns.tokens) for i in range(ns.repeats)] for words in ns.prompt_words
        }
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        lines = [line for line in log_path.read_text(errors="replace").splitlines() if "Error" in line]
        result["error"] = f"{exc}; {lines[-1][:300]}" if lines else str(exc)
    finally:
        memory.__exit__()
        result["gpu_mib"] = [peak - h for peak, h in zip(memory.peak, held)]
        stop(proc)
    text = log_path.read_text(errors="replace")
    for key, pattern in (("moe", r"(MoE decode, .*)"), ("exchange", r"GPU exchange: (.*)")):
        if found := re.findall(pattern, text):
            result[key] = found[-4:]
    return result


def summarize(results: dict, labels: dict[str, str]) -> str:
    rows = [("configuration", "prompt", "prefill tok/s", "decode tok/s", "range", "drafts", "peak MiB")]
    for name, r in results.items():
        if "error" in r:
            rows.append((labels[name], "FAILED: " + r["error"][:120], "", "", "", "", ""))
            continue
        for runs in r["runs"].values():
            decode = [x["predicted_per_second"] for x in runs]
            drafted = sum(x.get("draft_n", 0) for x in runs)
            rows.append((
                labels[name], str(runs[0]["prompt_n"]), f"{statistics.median(x['prompt_per_second'] for x in runs):.0f}",
                f"{statistics.median(decode):.1f}", f"{min(decode):.1f}-{max(decode):.1f}",
                f"{sum(x.get('draft_n_accepted', 0) for x in runs) / drafted:.0%}" if drafted else "-", "/".join(map(str, r["gpu_mib"])),
            ))
    widths = [max(len(row[i]) for row in rows if len(row) > i and (i != 1 or not row[1].startswith("FAILED"))) for i in range(7)]
    table = "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows)
    notes = [f"{labels[name]}:\n    " + "\n    ".join(r[key]) for name, r in results.items() for key in ("moe", "exchange") if r.get(key)]
    return "\n".join([table, "", *notes])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--gpus", type=int, default=2, help="GPUs for the split configurations")
    ap.add_argument("--only", default="", help="comma-separated configurations: " + ", ".join(configs(2)))
    ap.add_argument("--vram-gb", type=lambda s: [float(x) for x in s.split(",")], default=None, help="hard limit per GPU, one value for all or one each (8,16), to stand in for smaller cards: a helper process occupies the rest. A limit above the card's memory leaves it whole")
    ap.add_argument("--prompt-words", type=lambda s: [int(x) for x in s.split(",")], default=[40, 900])
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--trace", action="store_true", help="record a kernel-level trace of decode steps into the log directory (slows them)")
    ap.add_argument("--port", type=int, default=18500)
    ap.add_argument("--load-timeout", type=int, default=1200)
    ap.add_argument("--out", default="multi_gpu_results.json")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ns = ap.parse_args(argv[:cut])
    ns.serve_args = argv[cut + 1 :]

    known = configs(ns.gpus)
    names = [n for n in ns.only.split(",") if n] or list(known)
    if unknown := [n for n in names if n not in known]:
        ap.error(f"unknown configuration {', '.join(unknown)}; known: {', '.join(known)}")
    out = Path(ns.out).resolve()
    log_dir = out.with_suffix(".logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    labels = {n: known[n][0] for n in names}
    print(subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout)
    held = [0] * len(gpu_memory())
    ballast = None
    if ns.vram_gb:
        total = gpu_memory("total")
        caps = ns.vram_gb * len(total) if len(ns.vram_gb) == 1 else ns.vram_gb
        if len(caps) != len(total):
            ap.error(f"--vram-gb has {len(caps)} values for {len(total)} GPUs")
        ballast = Ballast([round(gb * 1024) for gb in caps])
        held = ballast.held
        usable = "/".join(str(t - h) for t, h in zip(total, held))
        print(f"GPUs limited to {'/'.join(f'{gb:g}' for gb in caps)} GB: {usable} of {'/'.join(map(str, total))} MiB usable")
    results: dict = {}
    for name in names:
        label, flags, env = known[name]
        print(f"[{time.strftime('%H:%M:%S')}] {label} ...", flush=True)
        results[name] = run(name, flags, env, ns, log_dir, held)
        out.write_text(json.dumps({"vram_gb": ns.vram_gb, "results": results}, indent=1))
        print(summarize({name: results[name]}, labels), flush=True)
    if ballast:
        ballast.close()
    print("\n" + summarize(results, labels))
    print(f"\nwritten to {out}; server logs in {log_dir}")
    sys.exit(any("error" in r for r in results.values()))


if __name__ == "__main__":
    main()
