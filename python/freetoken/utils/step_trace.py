"""FREETOKEN_STEP_TRACE=PATH: a kernel-level trace of a few decode steps, graph replays included.

Skips FREETOKEN_STEP_TRACE_SKIP decode steps (default 60), records FREETOKEN_STEP_TRACE_STEPS (default 20), and writes
(FREETOKEN_STEP_TRACE_PREFILL=1: counts prefill chunks instead, skipping 1 and recording 1 by default)
PATH.rankN.json: the wall time per step, the GPU's busy and idle time, and GPU time per kernel. ``.gz`` next to it is the
full Chrome trace. Tracing slows the traced steps, so compare shares, not throughput.
"""

from __future__ import annotations

import json
import os
import time

import torch


class StepTrace:
    def __init__(self, path: str, rank: int):
        self.path = f"{path}.rank{rank}"
        self.prefill = os.getenv("FREETOKEN_STEP_TRACE_PREFILL") == "1"
        self.skip = int(os.getenv("FREETOKEN_STEP_TRACE_SKIP", "1" if self.prefill else "60"))
        self.steps = int(os.getenv("FREETOKEN_STEP_TRACE_STEPS", "1" if self.prefill else "20"))
        self.seen = 0
        self.prof = None

    @classmethod
    def from_env(cls, rank: int) -> StepTrace | None:
        path = os.getenv("FREETOKEN_STEP_TRACE")
        return cls(path, rank) if path else None

    def before_step(self, is_decode: bool) -> None:
        if self.seen > self.skip + self.steps:
            return
        ending = self.seen == self.skip + self.steps
        if is_decode == self.prefill and not (ending and self.prefill):  # a traced prefill ends at the decode after it
            return
        if self.seen == self.skip:
            torch.cuda.synchronize()
            self.prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            self.prof.__enter__()
            self.begin = time.perf_counter()
        elif ending and self.prof is not None:
            torch.cuda.synchronize()
            wall = time.perf_counter() - self.begin
            self.prof.__exit__(None, None, None)
            self._write(wall)
            self.prof = None
        self.seen += 1

    def _write(self, wall: float) -> None:
        self.prof.export_chrome_trace(self.path + ".trace.json.gz")
        import gzip

        with gzip.open(self.path + ".trace.json.gz", "rt") as f:
            events = [e for e in json.load(f)["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        events.sort(key=lambda e: e["ts"])
        by_name: dict[str, list[float]] = {}
        busy = end = 0.0
        gaps: dict[str, list[float]] = {}
        for e in events:
            row = by_name.setdefault(e["name"], [0, 0.0])
            row[0] += 1
            row[1] += e["dur"]
            if end and e["ts"] > end:
                gap = gaps.setdefault(e["name"], [0, 0.0])  # idle time, by the kernel that ended it
                gap[0] += 1
                gap[1] += e["ts"] - end
            busy += max(0.0, e["ts"] + e["dur"] - max(end, e["ts"]))
            end = max(end, e["ts"] + e["dur"])

        def table(rows: dict[str, list[float]]) -> list:
            top = sorted(rows.items(), key=lambda kv: -kv[1][1])[:40]
            return [[name[:110], round(n / self.steps, 1), round(us / self.steps / 1000, 3)] for name, (n, us) in top]

        report = {
            "steps": self.steps, "wall_ms": round(wall / self.steps * 1000, 2), "busy_ms": round(busy / self.steps / 1000, 2),
            "columns": ["name", "calls per step", "ms per step"], "kernels": table(by_name), "idle_before": table(gaps),
        }
        with open(self.path + ".json", "w") as f:
            json.dump(report, f, indent=1)
