#!/usr/bin/env python3
"""The test gate: one command that decides whether a commit is good enough.

    python scripts/gate.py quick      while working: lint, CPU tests, short fuzz
    python scripts/gate.py merge      before merging: everything on the GPU, default fuzz, a real model
    python scripts/gate.py release    before tagging: merge + install the built wheel in a clean environment
    python scripts/gate.py nightly    long fuzz with fresh random cases
    python scripts/gate.py status     who holds the GPU lock, and about when it will be free

merge takes 4 to 8 minutes on a laptop RTX 4060, longer when kernels must be compiled; "status" and the first lines of a run show recent times.
A step that passed before on the same code, packages, GPU and settings is not run again (--fresh runs it anyway;
release always does). Editing only documentation therefore costs seconds. Failed tests are tried on the base commit
too, so the report says which failures are new. They all fail the gate, new or not.

This file is identical in the ruskin and ruskinfer repos; per-repo steps are in STEPS below.
Hosted CI has no GPU, so this runs on a developer's machine. --post records the result on the commit in GitHub.

The gate never hides a problem: a failed step fails the gate, and a step that could not run makes the result
INCOMPLETE, which is not a pass. PYTEST_ADDOPTS is ignored, because it could leave tests out. Do not add retries, allow-lists or
looser tolerances to get a pass.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".gate"
NAME = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
INFER = NAME == "ruskinfer"
PACKAGE = "freetoken" if INFER else "ruskin"
SRC = ROOT / "python" if INFER else ROOT
KERNEL_DIR = "python/freetoken/kernel/" if INFER else "ruskin/kernels/"
HARNESS = "tests/harness/test_kernel_harness.py"
PASS, FAIL, SKIP = "pass", "FAIL", "NOT RUN"
STORE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ruskin-gate"  # shared by all checkouts
LOCK = Path("/tmp") / f"ruskin-gate-{os.getuid()}.lock"

# (memory cap in GB, free RAM in GB to wait for) per step. Swap is off: a step over its cap dies at once instead of
# paging for 20 minutes, which is how one oversized test once made a 6-minute gate take 45.
RAM = {"real-model": (26, 24)}
DEFAULT_RAM = (14, 10)
WAIT_MIN = 30

REUSABLE = {"cpu-tests", "all-tests", "fuzz-quick", "fuzz", "real-model"}
REUSE_DAYS = 7
DOCS = re.compile(r"(^|/)(docs|notebooks|branding)/|\.(md|ipynb|png|svg|jpg)$|(^|/)(LICENSE|NOTICE)$|^\.github/")
# Variables of the desktop, terminal or agent session. The steps do not get them, so they cannot change a result; every
# other variable is part of the fingerprint. PYTHONPATH is set for each step.
SESSION_ENV = re.compile(
    r"(CLAUDE|ANTHROPIC_|MCP_|GNOME_|GTK_|QT_|GDM|GJS_|GIO_|IM_CONFIG|SSH_|VTE_|TMUX|ELECTRON_|MEMORY_PRESSURE_|GATE_|"
    r"XDG_(SESSION|CURRENT|MENU|SEAT|VTNR|CONFIG_DIRS|DATA_DIRS|ACTIVATION)).*|"
    r"_|PWD|OLDPWD|SHLVL|TERM|TERM_PROGRAM.*|COLORTERM|COLUMNS|LINES|WINDOWID|LS_COLORS|LESSOPEN|LESSCLOSE|AI_AGENT|DISPLAY|"
    r"WAYLAND_DISPLAY|XAUTHORITY|XMODIFIERS|SESSION_MANAGER|DESKTOP_SESSION|CHROME_DESKTOP|JOURNAL_STREAM|INVOCATION_ID|"
    r"MANAGERPID|SYSTEMD_EXEC_PID|PYTHONPATH|PYTEST_ADDOPTS|PYTEST_PLUGINS|PYTEST_CURRENT_TEST|PYTEST_VERSION")
BUS_ENV = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")  # systemd-run needs these; they differ per login

# Where tests look for models. A test skips when its model is absent, so what is there is part of the fingerprint.
MODEL_DIRS = [Path.home() / "models", Path("/mnt/nvme/models"), Path.home() / ".cache/huggingface/hub"]

# The subset hosted CI runs for ruskinfer (keep in step with .github/workflows/ci.yml).
INFER_CPU_TESTS = ["tests/test_ruskinfer.py", "tests/test_pypi_wsl_ux.py", "tests/kernels/test_kernel_cache_version.py",
                   "tests/daemon", "tests/server", "tests/scheduler", "tests/kvcache/radix", "tests/tokenizer",
                   "tests/utils"]

STEPS = {
    "quick": ["imports", "lint", "fuzz-coverage", "cpu-tests", "fuzz-quick"],
    "merge": ["imports", "lint", "fuzz-coverage", "all-tests", "fuzz", "real-model"],
    "release": ["imports", "lint", "fuzz-coverage", "all-tests", "fuzz", "real-model", "clean-install"],
    "nightly": ["imports", "fuzz-nightly"],
}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotePath=false", *args], capture_output=True, text=True, check=True).stdout.strip()


def settings() -> dict[str, str]:
    """The environment that a step may depend on."""
    return {k: v for k, v in os.environ.items() if k not in BUS_ENV and not SESSION_ENV.fullmatch(k)}


def child_env(**extra: str) -> dict:
    env = settings() | {k: os.environ[k] for k in BUS_ENV if k in os.environ}
    # The tree under test must win over any editable install of another checkout, also in subprocesses.
    env["PYTHONPATH"] = str(SRC)
    env.setdefault("PYTHONFAULTHANDLER", "1")
    # torch.compile keeps its cache in /tmp, which a reboot empties: ruskin's tests then took 13 minutes, not 1.5.
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(STORE / "torchinductor"))
    bin_dir = Path(sys.executable).parent
    path = [str(bin_dir)]
    if INFER:
        env.setdefault("FREETOKEN_OFFLINE", "1")
        # A checkout has the version of the last release, so it would load that release's compiled kernels, not its own.
        env["FREETOKEN_DISABLE_KERNEL_CACHE"] = "1"
        for cu in sorted(Path(sys.prefix).glob("lib/python*/site-packages/nvidia/cu*")):  # as scripts/env.sh does
            if (cu / "bin" / "nvcc").exists():
                env["CUDA_HOME"] = str(cu)
                env["CPATH"] = f"{cu / 'include'}:{env['CPATH']}" if env.get("CPATH") else str(cu / "include")
                path.append(str(cu / "bin"))
                break
    env["PATH"] = ":".join(path + [env.get("PATH", "")])
    env.update(extra)
    return env


# A run that ended like this says nothing about the code.
NO_VERDICT = re.compile(r"out of memory|OutOfMemoryError|MemoryError|No space left on device|Cannot allocate memory", re.I)


class Gate:
    def __init__(self, args):
        self.args = args
        self.results: list[dict] = []
        self.capped = args.max_ram_gb != 0 and can_cap()
        self.logs = OUT / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------------------------------- running things

    def run(self, step: str, cmd: list, timeout_min: float, env: dict | None = None, cwd: Path = ROOT):
        """Run ``cmd`` with its output in the step's log. Returns (exit code, log text)."""
        log = self.logs / f"{step}.log"
        with open(log, "w") as f:
            proc = subprocess.Popen(self.cap(step, cmd), cwd=cwd, env=env or child_env(), stdout=f,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=timeout_min * 60)
            except BaseException as e:
                stop(proc)
                if not isinstance(e, subprocess.TimeoutExpired):
                    raise
                code = 124
                f.write(f"\ngate: stopped after {timeout_min:g} minutes\n")
        return code, log.read_text(errors="replace")

    def ram(self, step: str) -> tuple[int, int]:
        cap, need = RAM.get(step, DEFAULT_RAM)
        return (self.args.max_ram_gb, min(need, self.args.max_ram_gb)) if self.args.max_ram_gb > 0 else (cap, need)

    def cap(self, step: str, cmd: list) -> list[str]:
        """``cmd`` in a unit of its own, so that a runaway test cannot take the desktop, or the gate, down with it."""
        cmd = [str(c) for c in cmd]
        if not self.capped:
            return cmd
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={self.ram(step)[0]}G", "-p", "MemorySwapMax=0",
                *cmd]

    def wait_for_room(self, step: str) -> str:
        """Wait until the machine has room for ``step``. Returns why not, or ''."""
        need, deadline, told = self.ram(step)[1], time.time() + WAIT_MIN * 60, False
        while True:
            free, others = free_ram_gb(), gpu_jobs()
            why = f"{free:.0f} GB RAM free, needs {need}" if free < need else \
                  f"another program is using the GPU ({others[0]})" if others else ""
            if not why or time.time() > deadline:
                return why and f"{why}; gave up after {WAIT_MIN} minutes"
            if not told:
                print(f"waiting: {why}\n{'':17}", end="", flush=True)
                told = True
            time.sleep(5)

    def pytest(self, step: str, args: list, timeout_min: float, **env: str):
        code, text = self.run(step, [sys.executable, "-m", "pytest", "-q", "-rfEs", *args], timeout_min,
                              child_env(**env))
        tail = [ln for ln in text.splitlines() if re.search(r"\b\d+ (passed|failed|skipped|error)", ln)]
        detail = re.sub(r"^=+ | =+$", "", tail[-1]) if tail else f"exit code {code}"
        failed = sorted({ln.split(" - ")[0].split(" ", 1)[1] for ln in text.splitlines()
                         if ln.startswith(("FAILED ", "ERROR "))})
        if code in (137, -signal.SIGKILL):
            return FAIL, f"killed: out of memory? (cap {self.ram(step)[0]} GB; see also memguard's log)", failed
        if code == 0 and not re.search(r"\b\d+ passed", detail):
            return FAIL, f"no test passed ({detail})", failed
        if code and failed:
            detail, failed = self.compare(step, args, detail, failed, env, text)
        return (PASS if code == 0 else FAIL), detail, failed

    def compare(self, step: str, args: list, detail: str, failed: list[str], env: dict, text: str):
        """Run the failed tests on the base commit as well and say which failures are new. This changes no verdict."""
        try:
            sha = git("merge-base", "HEAD", self.args.base)
            if git("rev-parse", "HEAD") == sha and not git("status", "--porcelain"):
                return detail, failed
            native = ["python/freetoken/kernel/csrc", "setup.py"]
            if INFER and git("diff", "--name-only", sha, "--", *native):
                return f"{detail}; not compared with {self.args.base}, whose compiled extensions differ", failed
        except subprocess.CalledProcessError:
            return detail, failed
        # What passed on the base. A failure there is never remembered: it may have been a hiccup, and "old" excuses bugs.
        record = STORE / f"base-{NAME}-{sha[:12]}-{step}-{machine_digest()[:12]}.json"
        passed = set(load(record, []))
        cases = replays(text)
        with tempfile.TemporaryDirectory(prefix="gate-base-", dir=OUT) as tmp:
            base = Path(tmp)
            archive = subprocess.run(["git", "-C", str(ROOT), "archive", sha], capture_output=True, check=True)
            subprocess.run(["tar", "x", "-C", tmp], input=archive.stdout, check=True)
            for so in SRC.rglob("*.so"):
                dest = base / so.relative_to(ROOT)
                if OUT not in so.parents and dest.parent.is_dir():
                    shutil.copy2(so, dest)

            def pytest(tree: Path, *more: str, **extra: str) -> str:
                tree_env = child_env(**env, **extra) | {"PYTHONPATH": str(tree / SRC.relative_to(ROOT))}
                return self.run(f"{step}-base", [sys.executable, "-m", "pytest", "-q", "-rA", *more], 30, tree_env, tree)[1]

            def replay_fails(tree: Path, case: str) -> bool:
                # Only the harness's own verdict counts: a base without this kernel fails to replay it, too.
                out = pytest(tree, "tests/harness", "-k", "replay", HARNESS_REPLAY=case)
                return bool(re.search(r"^FAILED .*replay", out, re.M) and re.search(r"^E\s+\S*HarnessFailure: ", out, re.M)
                            and not NO_VERDICT.search(out))

            old, by_name = [], []
            for t in failed:
                # The fuzzer draws other cases after any edit, and when fewer tests run, so the same test passing or
                # failing on the base proves nothing. The failing case itself does.
                case = cases.get(t)
                if case and case not in passed and replay_fails(base, case):
                    old.append(t)
                    continue
                if case and replay_fails(ROOT, case):
                    passed.add(case)
                else:  # not a fuzz test, or a check that cannot be replayed from its case
                    by_name.append(t)
            todo = [t for t in by_name if t not in passed]
            # pytest runs nothing at all when one of the names does not exist, so ask for the names first.
            files = sorted({f for t in todo if (base / (f := t.split("::")[0])).is_file()})
            there = set(pytest(base, "--collect-only", *files).splitlines()) if files else set()
            if todo := [t for t in todo if t in there]:
                out = pytest(base, *[a for a in args if a.startswith("--hypothesis-seed")], *todo)
                base_cases = replays(out)
                result = {t: word for ln in out.splitlines() for word in ("PASSED", "FAILED", "ERROR")
                          for t in todo if ln.startswith(word) and ln[len(word) + 1:].split(" - ")[0].strip() == t}
                # Anything but a clear failure on the base, of the same case if there is one, leaves the test new.
                if not NO_VERDICT.search(out):
                    old += [t for t in todo if result.get(t) in ("FAILED", "ERROR") and base_cases.get(t) == cases.get(t)]
                passed |= {t for t in todo if result.get(t) == "PASSED" and t not in cases}
            save(record, sorted(passed))
        new = [t for t in failed if t not in old]
        return (f"{detail}; {len(new)} NEW, {len(old)} also fail on {self.args.base} {sha[:7]}",
                [f"NEW  {t}" for t in new] + [f"old  {t}" for t in sorted(old)])

    # ---------------------------------------------------------------------------------------------- steps

    def imports(self):
        """Several checkouts share one venv whose editable install points at only one of them."""
        code, text = self.run("imports", [sys.executable, "-c",
                                          f"import {PACKAGE} as p; print('IMPORTED', p.__file__)"], 2, cwd=OUT)
        m = re.search(r"IMPORTED (.+)", text)
        if code or not m:
            return FAIL, f"cannot import {PACKAGE}", []
        where = Path(m[1]).resolve()
        if not where.is_relative_to(SRC):
            return FAIL, f"tests would run {where}, not this checkout", []
        return PASS, str(where.parent), []

    def lint(self):
        if INFER:
            code, text = self.run("lint", [sys.executable, "-m", "compileall", "-q", "python/freetoken"], 5)
            return (PASS if code == 0 else FAIL), "compileall", []
        code, text = self.run("lint", [sys.executable, "-m", "ruff", "check", "ruskin", "tests"], 5)
        return (PASS if code == 0 else FAIL), (text.strip().splitlines() or ["ruff"])[-1], []

    def fuzz_coverage(self):
        """A kernel file added on this branch needs a fuzzer entry; an edited one without an entry is reported."""
        try:
            base = git("merge-base", "HEAD", self.args.base)
        except subprocess.CalledProcessError:
            return SKIP, f"no common commit with {self.args.base}", []
        rows = [ln.split("\t") for ln in git("diff", "--name-status", "--no-renames", base).splitlines()]
        rows += [["A", f] for f in git("ls-files", "--others", "--exclude-standard").splitlines()]
        harness = (ROOT / HARNESS).read_text()
        added, edited = [], []
        for status, path in rows:
            stem = Path(path).stem
            if not path.startswith(KERNEL_DIR) or not path.endswith(".py") or status == "D" or stem == "__init__":
                continue
            src = (ROOT / path).read_text(errors="replace")
            if not re.search(r"@triton\.jit|\btl\.|@gluon\.jit", src):
                continue  # a helper, not a GPU kernel
            if not re.search(rf"(import|\.)\s*{re.escape(stem)}\b", harness):
                (added if status == "A" else edited).append(path)
        if added:
            return FAIL, "new kernels without a fuzzer entry", added + edited
        if edited:
            return PASS, f"WARNING: {len(edited)} edited kernel file(s) have no fuzzer entry", edited
        return PASS, "every changed kernel is fuzzed" if rows else "no changes", []

    def cpu_tests(self):
        if INFER:
            return self.pytest("cpu-tests", ["-m", "not slow and not needs_weights", *INFER_CPU_TESTS], 20)
        return self.pytest("cpu-tests", ["-m", "not gpu", "--ignore=tests/harness", "tests"], 20)

    def all_tests(self):
        return self.pytest("all-tests", ["--ignore=tests/harness", "tests"], 90)

    # Fixed seed for quick and merge, so that the same commit gives the same answer; nightly explores.
    def fuzz_quick(self):
        return self.pytest("fuzz-quick", ["--hypothesis-seed=0", "tests/harness"], 20, HARNESS_PROFILE="quick")

    def fuzz(self):
        return self.pytest("fuzz", ["--hypothesis-seed=0", "tests/harness"], 60, HARNESS_PROFILE="default")

    def fuzz_nightly(self):
        seed = int(time.time())
        status, detail, failed = self.pytest("fuzz-nightly", [f"--hypothesis-seed={seed}", "tests/harness"], 420,
                                             HARNESS_PROFILE="thorough")
        return status, f"{detail}; seed {seed}", failed

    def real_model(self):
        model = self.args.model
        if not model:
            return SKIP, "set GATE_MODEL (or --model) to a local GGUF", []
        if not Path(model).is_file():
            return SKIP, f"{model} does not exist", []
        return self.real_serve(model) if INFER else self.real_train(model)

    def real_train(self, model: str):
        """Fine-tune the real model for a few steps: the loss must fall and an adapter must come out."""
        steps = 6
        with tempfile.TemporaryDirectory(prefix="gate-", dir=OUT) as tmp:
            data, run = Path(tmp) / "data.jsonl", Path(tmp) / "run"
            with open(data, "w") as f:
                for i in range(96):  # an invented fact: the base model cannot know it, so the loss starts high
                    q = f"What is the gate code for door {i % 8}?"
                    f.write(json.dumps({"prompt": q, "completion": f"The gate code is heron-{(i % 8) * 37 + 11}."}) + "\n")
            code, _ = self.run("real-model", [
                sys.executable, "-m", "ruskin", "train", "--model", model, "--data", data, "--out", run,
                "--preset", "standard", "--steps", steps, "--examples", 16, "--warmup", 1, "--lr", "1e-3"], 60)
            if code:
                return FAIL, f"ruskin train exited with {code}", []
            losses = [r["loss"] for r in map(json.loads, (run / "log.jsonl").read_text().splitlines()) if "loss" in r]
            curve = " ".join(f"{x:.3f}" for x in losses)
            if len(losses) != steps or not all(x == x and abs(x) < 1e6 for x in losses):
                return FAIL, f"expected {steps} finite losses, got: {curve}", []
            if losses[-1] > 0.8 * losses[0]:
                return FAIL, f"loss did not fall by 20%: {curve}", []
            for name in ("adapter.safetensors", "adapter.gguf"):
                if not (run / name).is_file() or (run / name).stat().st_size < 1024:
                    return FAIL, f"{name} was not written", []
            return PASS, f"loss {curve}; adapter exported", []

    def real_serve(self, model: str):
        """Serve the real model and ask questions whose answers do not depend on rounding."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = self.logs / "real-model.log"
        with open(log, "w") as f:
            proc = subprocess.Popen(self.cap("real-model", [sys.executable, "-m", "freetoken.ruskin_serve", model,
                                                            "--host", "127.0.0.1", "--port", port]),
                                    cwd=ROOT, env=child_env(), stdout=f,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                base, deadline = f"http://127.0.0.1:{port}/v1", time.time() + 30 * 60
                while True:
                    if proc.poll() is not None:
                        return FAIL, f"server exited with {proc.returncode} before it was ready", []
                    if time.time() > deadline:
                        return FAIL, "server was not ready after 30 minutes", []
                    try:
                        name = fetch(f"{base}/models", timeout=5)["data"][0]["id"]
                        break
                    except OSError:
                        time.sleep(3)
                wrong = []
                for question, answer in (("What is the capital of France? Answer with one word.", "paris"),
                                         ("What is 17 + 25? Answer with the number only.", "42"),
                                         ("Which planet is known as the Red Planet? Answer with one word.", "mars")):
                    msg = fetch(f"{base}/chat/completions", {
                        "model": name, "temperature": 0, "max_tokens": 1024,
                        "messages": [{"role": "user", "content": question}]}, timeout=600)["choices"][0]["message"]
                    if answer not in (msg.get("content") or "").lower():
                        wrong.append(f"{question} -> {(msg.get('content') or '')[:120]!r}")
                return (FAIL, "wrong answers", wrong) if wrong else (PASS, "3 of 3 answers correct", [])
            except (OSError, KeyError, ValueError) as e:
                return FAIL, f"request failed: {e!r}", []
            finally:
                stop(proc)

    def clean_install(self):
        """Build the wheel and use it like a customer: a new environment, away from the source tree."""
        uv = shutil.which("uv")
        if not uv:
            return SKIP, "uv is not installed", []
        with tempfile.TemporaryDirectory(prefix="ruskin-clean-") as tmp:
            tmp = Path(tmp)
            env = child_env()
            env.pop("PYTHONPATH")
            build = [uv, "build", "--wheel", "--out-dir", tmp / "dist"]
            if INFER:  # setup.py needs the environment's torch
                build += ["--no-build-isolation", "--python", sys.executable]
            code, _ = self.run("clean-install-build", build, 60, env)
            wheels = list((tmp / "dist").glob("*.whl"))
            if code or len(wheels) != 1:
                return FAIL, "the wheel did not build", []
            py = tmp / "venv" / "bin" / "python"
            code, _ = self.run("clean-install-venv", [uv, "venv", "--python", "3.12", tmp / "venv"], 5, env, tmp)
            if code == 0:
                code, _ = self.run("clean-install", [uv, "pip", "install", "--python", py, wheels[0]], 60, env, tmp)
            if code:
                return FAIL, "the wheel did not install", []
            cli = tmp / "venv" / "bin"
            checks = [[cli / "ruskin-serve", "--version"], [cli / "ruskin-serve", "--help"]] if INFER else \
                     [[cli / "ruskin", "--version"], [cli / "ruskin", "doctor"]]
            for i, cmd in enumerate(checks):
                code, _ = self.run(f"clean-install-check{i}", cmd, 10, env, tmp)
                if code:
                    return FAIL, f"{Path(cmd[0]).name} {cmd[1]} exited with {code}", []
            return PASS, f"{wheels[0].name} installs and runs", []

    # ---------------------------------------------------------------------------------------------- report

    def main(self) -> int:
        level = self.args.level
        start = time.time()
        # Another commit's tests must not be credited to this one: note what the tree is now and check at the end.
        state, files, code = tree_state(), files_digest(ROOT, SRC), fingerprint(self.args.model)
        for step in STEPS[level]:
            print(f"  {step:<15}", end="", flush=True)
            t = time.time()
            saved = STORE / f"pass-{NAME}-{step}-{code}.json"
            reuse = step in REUSABLE and level != "release" and not self.args.fresh and earlier_pass(saved)
            try:
                if reuse:
                    status, detail, items = PASS, f"reused, same code as {reuse['commit'][:10]}: {reuse['detail']}", []
                elif step in REUSABLE | {"fuzz-nightly"} and (why := self.wait_for_room(step)):
                    status, detail, items = SKIP, why, []
                else:
                    t = time.time()
                    status, detail, items = getattr(self, step.replace("-", "_"))()
            except Exception as e:  # noqa: BLE001 - a crash in the gate is a failed gate
                status, detail, items = FAIL, f"gate error: {e!r}", []
            self.results.append(dict(step=step, status=status, detail=detail, items=items, reused=bool(reuse),
                                     seconds=round(time.time() - t, 1)))
            print(f"{status:<8} {(time.time() - t) / 60:5.1f} min  {detail}")
            for item in items:
                print(f"{'':17}- {item}")
            if step == "imports" and status == FAIL:
                break
        moved = tree_state() != state or files_digest(ROOT, SRC) != files
        # Other things that count, such as a model that finished downloading, only rule out reusing this result.
        same = not moved and fingerprint(self.args.model) == code
        for r in self.results:
            if r["step"] in REUSABLE and r["status"] == PASS and not r["reused"] and same:
                save(STORE / f"pass-{NAME}-{r['step']}-{code}.json",
                     dict(commit=state[0], detail=r["detail"], time=time.time()))
        statuses = {r["status"] for r in self.results}
        verdict = "FAIL" if FAIL in statuses else "INCOMPLETE" if SKIP in statuses or moved else "PASS"
        if moved:
            print("\n  The files changed while the gate was running, so this result belongs to no commit.")
        sha, dirty = state[0], bool(state[1])
        report = dict(repo=NAME, level=level, verdict=verdict, commit=sha, dirty=dirty, tree_moved=moved,
                      gpu=gpu_name(), minutes=round((time.time() - start) / 60, 1),
                      finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), steps=self.results)
        path = OUT / f"{sha[:10]}{'-dirty' if dirty else ''}-{level}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        if not any(r["reused"] for r in self.results):
            times = STORE / f"minutes-{NAME}-{level}.json"
            save(times, (load(times, []) + [report["minutes"]])[-5:])
        print(f"\n{verdict}  {NAME} {level} gate on {sha[:10]}{' + uncommitted changes' if dirty else ''} "
              f"in {report['minutes']} min\n  report {path}\n  logs   {self.logs}")
        if self.args.post:
            if dirty or moved:
                print("  Not posted: commit your changes and run the gate on the commit.")
                return 1
            post(report)
        return 0 if verdict == "PASS" else 1


def stop(proc: subprocess.Popen) -> None:
    """Stop a process group that this script started."""
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            continue


def fetch(url: str, body: dict | None = None, timeout: float = 60) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def replays(text: str) -> dict[str, str]:
    """The case that the kernel fuzzer printed for each failed test in a pytest log."""
    cases, test = {}, ""
    for ln in text.splitlines():
        if m := re.match(r"_{3,} (\S+) _{3,}$", ln):
            test = f"{HARNESS}::{m[1]}"
        elif test and (m := re.search(r"reproduce: HARNESS_REPLAY='(\{.*?\})'", ln)):
            cases[test] = m[1]
    return cases


def load(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def earlier_pass(path: Path) -> dict | None:
    record = load(path, None)
    return record if record and time.time() - record["time"] < REUSE_DAYS * 86400 else None


def files_digest(root: Path, src: Path) -> str:
    """All files of a checkout but documentation, and its compiled extensions."""
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            capture_output=True, check=True).stdout
    files = {f for f in os.fsdecode(listed).split("\0") if f and not DOCS.search(f)}
    files |= {str(rel) for p in src.rglob("*.so") if not {".gate", "build"} & set((rel := p.relative_to(root)).parts)}
    h = hashlib.sha256()
    for f in sorted(files):
        path = root / f
        h.update(os.fsencode(f) + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b"missing")
    return h.hexdigest()


def other_checkouts() -> list[str]:
    """The state of the other packages that this environment imports from a source checkout (the companion repo)."""
    out = []
    for d in importlib.metadata.distributions():
        info = json.loads(d.read_text("direct_url.json") or "{}")
        if info.get("dir_info", {}).get("editable") and d.name != NAME:
            root = Path(urllib.request.url2pathname(urllib.parse.urlparse(info["url"]).path))
            try:
                out.append(f"{d.name} {files_digest(root, root)}")
            except (OSError, subprocess.CalledProcessError):
                out.append(f"{d.name} unknown {time.time()}")  # cannot tell, so never the same
    return sorted(out)


def machine_digest() -> str:
    """Python, packages, GPU, driver and settings."""
    packages = sorted(f"{d.name}=={d.version}" for d in importlib.metadata.distributions())
    return hashlib.sha256(json.dumps([sys.version, smi("--query-gpu=uuid,driver_version", "--format=csv,noheader"), packages,
                                      other_checkouts(), sorted(settings().items())]).encode()).hexdigest()


def as_path(value: str) -> Path | None:
    """An existing file or folder that a setting names, seen from the repo, where the steps run."""
    try:
        path = (ROOT / Path(value).expanduser()).resolve()
        return path if value and path.exists() else None
    except (OSError, RuntimeError, ValueError):  # too long, unknown ~user, NUL byte: not a path
        return None


def models_digest(model: str) -> str:
    """Name, size and time of every file where tests look for models, or that a setting points to."""
    whole_disk = {Path("/"), Path.home().resolve(), *Path.home().resolve().parents}  # too much to walk
    ours = [as_path(v) for k, v in settings().items() if k.startswith(("RUSKIN", "FREETOKEN_"))]
    others = [as_path(v) for v in settings().values() if v.startswith(("/", "~")) and ":" not in v]
    paths = [p for p in [*ours, *others, as_path(model)] if p and p.is_file()]
    dirs = MODEL_DIRS + [p for p in ours if p and p not in whole_disk]
    if as_path(model):  # and what lies next to it: other shards, mmproj. Next to a link, not to what it points to
        beside = (ROOT / Path(model).expanduser()).parent
        if beside.resolve() in whole_disk:
            paths += [p for p in beside.iterdir() if p.is_file()]
        else:
            dirs.append(beside)
    for top in dirs:
        if top.is_dir():
            for where, subdirs, names in os.walk(top):
                subdirs[:] = [d for d in subdirs if d not in (".locks", ".git")]
                paths += [Path(where, n) for n in names + subdirs if n in names or Path(where, n).is_symlink()]
    rows = set()
    for p in paths:
        try:
            s = p.stat()
            rows.add((str(p), s.st_size, s.st_mtime_ns))
        except OSError:
            rows.add((str(p), -1, -1))
    return hashlib.sha256(json.dumps([model, sorted(rows)]).encode()).hexdigest()


def fingerprint(model: str) -> str:
    """Everything a test result may depend on. When in doubt something counts: that costs time, never hides a failure."""
    parts = [files_digest(ROOT, SRC), machine_digest(), models_digest(model)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]


def smi(*args: str) -> str:
    """nvidia-smi's answer; '' without it or without a GPU."""
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def can_cap() -> bool:
    """Containers and some SSH or WSL sessions have systemd-run but no user session for it to talk to."""
    if not shutil.which("systemd-run"):
        return False
    probe = ["systemd-run", "--user", "--scope", "-q", "-p", "MemorySwapMax=0", "true"]
    ok = subprocess.run(probe, capture_output=True, env=child_env()).returncode == 0
    if not ok:
        print("  note: systemd-run does not work here, so the steps run without a memory cap")
    return ok


def free_ram_gb() -> float:
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20


def gpu_jobs() -> list[str]:
    """Programs computing on the GPU. The desktop's own (a browser, say) hold little memory and do not count."""
    out = smi("--query-compute-apps=pid,name,used_memory", "--format=csv,noheader,nounits")
    rows = [ln.split(", ") for ln in out.splitlines()]
    return [f"pid {r[0]}, {Path(r[1]).name}" for r in rows if len(r) == 3 and r[2].isdigit() and int(r[2]) > 500]


def lock_status() -> str:
    """Who holds the GPU lock. '' when it is free."""
    with open(LOCK, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return ""
        except BlockingIOError:
            f.seek(0)
            text = f.read()
    try:
        who = json.loads(text)
        os.kill(who["pid"], 0)
    except (ValueError, OSError):
        return "a job other than the gate holds the GPU lock"
    usual = load(STORE / f"minutes-{who['repo']}-{who['level']}.json", [])
    ran = (time.time() - who["start"]) / 60
    left = f"usually takes {sorted(usual)[len(usual) // 2]:.0f} min" if usual else "no earlier times"
    return f"{who['repo']} {who['level']} gate in {who['path']} (pid {who['pid']}), {ran:.0f} min in, {left}"


def tree_state() -> tuple[str, str, str]:
    return git("rev-parse", "HEAD"), git("status", "--porcelain"), git("diff", "HEAD")


def gpu_name() -> str:
    return smi("--query-gpu=name", "--format=csv,noheader").replace("\n", ", ")


def post(report: dict) -> None:
    slug = re.search(r"github\.com[:/](.+?)(?:\.git)?$", git("remote", "get-url", "origin"))[1]
    bad = [r["step"] for r in report["steps"] if r["status"] != PASS]
    text = f"{report['verdict']} on {report['gpu']}" + (f": {', '.join(bad)}" if bad else "")
    if reused := sum(r["reused"] for r in report["steps"]):
        text += f" ({reused} steps reused from an earlier run on the same code)"
    subprocess.run(["gh", "api", f"repos/{slug}/statuses/{report['commit']}", "-f",
                    f"state={'success' if report['verdict'] == 'PASS' else 'failure'}", "-f",
                    f"context=gate/{report['level']}", "-f", f"description={text[:140]}", "--silent"], check=True)
    print(f"  posted gate/{report['level']} to {slug}@{report['commit'][:10]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("level", choices=[*STEPS, "status"])
    ap.add_argument("--model", default=os.environ.get("GATE_MODEL", ""), help="local GGUF (shard 1) for the real-model step")
    ap.add_argument("--base", default="origin/main", help="branch that fuzz-coverage and failed tests are compared with")
    ap.add_argument("--fresh", action="store_true", help="run every step, also those that passed on the same code")
    ap.add_argument("--max-ram-gb", type=int, default=int(os.environ.get("GATE_MAX_RAM_GB", "-1")),
                    help="memory cap for every step (systemd-run) in place of the built-in ones; 0 = none")
    ap.add_argument("--post", action="store_true", help="record the result on the commit in GitHub (needs gh)")
    args = ap.parse_args()
    if args.level == "status":
        print(lock_status() or "The GPU lock is free.")
        return 0

    if not gpu_name():
        sys.exit("gate: no NVIDIA GPU here. Without one, run the CPU tests listed in CONTRIBUTING.md.")
    OUT.mkdir(exist_ok=True)
    (OUT / ".gitignore").write_text("*\n")
    lock = open(LOCK, "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"Waiting for the GPU: {lock_status()}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    lock.truncate(0)
    lock.write(json.dumps(dict(repo=NAME, level=args.level, path=str(ROOT), pid=os.getpid(), start=time.time())))
    lock.flush()
    # Without this, killing the gate would leave its tests running and the lock free.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) != signal.SIG_IGN:  # nohup: closing the terminal must not stop the gate
            signal.signal(sig, lambda n, _: sys.exit(128 + n))
    if os.environ.get("PYTEST_ADDOPTS") or os.environ.get("PYTEST_PLUGINS"):
        print("note: the gate ignores PYTEST_ADDOPTS and PYTEST_PLUGINS")
    try:
        usual = load(STORE / f"minutes-{NAME}-{args.level}.json", [])
        print(f"{NAME} {args.level} gate" + (f" (recent full runs: {', '.join(map(str, usual))} min)" if usual else ""),
              flush=True)
        return Gate(args).main()
    finally:
        lock.truncate(0)


if __name__ == "__main__":
    sys.exit(main())
