"""scripts/gate.py must not report a pass it did not earn, nor call a new failure old."""
import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

GATE = Path(__file__).resolve().parents[1] / "scripts" / "gate.py"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """The gate, loaded from a small repo of its own with one passing test."""
    root = tmp_path / "repo"
    for path, text in {
        "scripts/gate.py": GATE.read_text(), "pyproject.toml": '[project]\nname = "ruskin"\n', "ruskin/__init__.py": "X = 1\n",
        "tests/test_a.py": "def test_ok():\n    pass\n\n\ndef test_old():\n    assert False\n", "README.md": "hello\n",
        ".gitignore": "*.so\n.gate/\n__pycache__/\n.pytest_cache/\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "base"], ["checkout", "-qb", "work"]):
        subprocess.run([*git, *cmd], check=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    spec = importlib.util.spec_from_file_location("gate_under_test", root / "scripts" / "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    monkeypatch.setattr(gate, "gpu_jobs", lambda: [])
    monkeypatch.setattr(gate, "MODEL_DIRS", [tmp_path / "models"])
    monkeypatch.setattr(gate, "other_checkouts", lambda: [])
    monkeypatch.setattr(gate, "free_ram_gb", lambda: 64.0)
    gate.OUT.mkdir()
    gate.root = root
    return gate


def _gate(gate, **kw):
    return gate.Gate(argparse.Namespace(**dict(dict(level="merge", model="", base="main", fresh=False, max_ram_gb=0,
                                                    post=False), **kw)))


@pytest.mark.parametrize("path, same", [("README.md", True), ("docs/guide.md", True), ("ruskin/__init__.py", False),
                                        ("tests/test_a.py", False), ("pyproject.toml", False), ("ruskin/new.py", False),
                                        ("ruskin/_ext.so", False), ("ruskin/table.json", False)])
def test_only_documentation_keeps_the_fingerprint(repo, path, same):
    before = repo.fingerprint("")
    (repo.root / path).parent.mkdir(exist_ok=True)
    with open(repo.root / path, "a") as f:
        f.write("# changed\n")
    assert (repo.fingerprint("") == before) is same


def test_fingerprint_covers_settings_and_the_model(repo, monkeypatch, tmp_path):
    before = repo.fingerprint("")
    monkeypatch.setenv("HARNESS_PROFILE", "quick")
    assert repo.fingerprint("") != before
    model = tmp_path / "m.gguf"
    model.write_bytes(b"1")
    first = repo.fingerprint(str(model))
    model.write_bytes(b"22")
    assert repo.fingerprint(str(model)) != first


def _steps(repo, monkeypatch, status):
    """A gate of one reusable step that returns ``status``; returns the list of its runs."""
    runs = []
    monkeypatch.setitem(repo.STEPS, "merge", ["fuzz"])
    monkeypatch.setitem(repo.STEPS, "release", ["fuzz"])
    monkeypatch.setattr(repo.Gate, "fuzz", lambda self: runs.append(1) or (status, "detail", []))
    return runs


def test_a_pass_is_reused_on_the_same_code_only(repo, monkeypatch):
    runs = _steps(repo, monkeypatch, repo.PASS)
    assert _gate(repo).main() == 0 and _gate(repo).main() == 0
    assert len(runs) == 1
    _gate(repo, fresh=True).main()
    _gate(repo, level="release").main()
    assert len(runs) == 3
    (repo.root / "ruskin/__init__.py").write_text("X = 2\n")
    _gate(repo).main()
    assert len(runs) == 4


@pytest.mark.parametrize("status", ["FAIL", "NOT RUN"])
def test_only_a_pass_is_reused(repo, monkeypatch, status):
    runs = _steps(repo, monkeypatch, status)
    assert _gate(repo).main() == 1 and _gate(repo).main() == 1
    assert len(runs) == 2


def test_an_old_pass_is_not_reused(repo, monkeypatch):
    runs = _steps(repo, monkeypatch, repo.PASS)
    _gate(repo).main()
    record, = repo.STORE.glob("pass-*.json")
    record.write_text(json.dumps(json.loads(record.read_text()) | {"time": time.time() - 8 * 86400}))
    _gate(repo).main()
    assert len(runs) == 2


def test_a_pass_is_not_recorded_when_files_change_during_the_run(repo, monkeypatch):
    _steps(repo, monkeypatch, repo.PASS)
    monkeypatch.setattr(repo.Gate, "fuzz", lambda self: (repo.root / "ruskin/__init__.py").write_text("X = 3\n")
                        and (repo.PASS, "detail", []))
    assert _gate(repo).main() == 1
    assert not list(repo.STORE.glob("pass-*.json"))


def test_a_step_without_room_is_not_a_pass(repo, monkeypatch):
    runs = _steps(repo, monkeypatch, repo.PASS)
    monkeypatch.setattr(repo, "WAIT_MIN", 0)
    monkeypatch.setattr(repo, "free_ram_gb", lambda: 1.0)
    assert _gate(repo).main() == 1
    assert not runs


@pytest.mark.parametrize("options", ["-k ok", "-vk ok", "'-k' ok", "@opts.txt", "-c alt.ini", "-o python_functions=test_ok"])
def test_pytest_addopts_cannot_leave_tests_out(repo, monkeypatch, options):
    (repo.root / "opts.txt").write_text("-k\nok\n")
    (repo.root / "alt.ini").write_text("[pytest]\naddopts = -k ok\n")
    monkeypatch.setenv("PYTEST_ADDOPTS", options)
    status, detail, _ = _gate(repo).pytest("all-tests", ["tests"], 2)
    assert status == "FAIL" and "1 failed, 1 passed" in detail


@pytest.mark.parametrize("name", ["RUSKINFER_X", "SGLANG_GDN_CHUNK_H_K", "OMP_NUM_THREADS", "ANYTHING_ELSE", "XDG_CACHE_HOME"])
def test_every_setting_that_a_step_sees_is_in_the_fingerprint(repo, monkeypatch, name):
    before = repo.fingerprint("")
    monkeypatch.setenv(name, "1")
    assert repo.fingerprint("") != before and repo.child_env()[name] == "1"


def test_steps_do_not_get_the_variables_that_the_fingerprint_leaves_out(repo, monkeypatch):
    before = repo.fingerprint("")
    monkeypatch.setenv("CLAUDE_X", "1")
    monkeypatch.setenv("SHLVL", "77")
    assert repo.fingerprint("") == before
    unseen = {k for k in repo.child_env() if k not in repo.settings()}
    assert unseen <= {*repo.BUS_ENV, "PYTHONPATH", "PYTHONFAULTHANDLER", "TORCHINDUCTOR_CACHE_DIR", "PATH",
                      "FREETOKEN_OFFLINE", "FREETOKEN_DISABLE_KERNEL_CACHE"}


def test_fingerprint_covers_models_that_tests_look_for(repo, tmp_path):
    before = repo.fingerprint("")
    (tmp_path / "models/a").mkdir(parents=True)
    (tmp_path / "models/a/m.gguf").write_bytes(b"1")
    assert repo.fingerprint("") != before


def test_fingerprint_covers_the_companion_checkout(repo, monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    monkeypatch.undo()

    class Dist:
        name, version = "companion", "1"

        def read_text(self, _):
            return json.dumps({"url": other.as_uri(), "dir_info": {"editable": True}})

    monkeypatch.setattr(repo.importlib.metadata, "distributions", lambda: [Dist()])
    before = repo.other_checkouts()
    (other / "x.py").write_text("X = 1\n")
    assert before and repo.other_checkouts() != before


def test_fingerprint_reads_files_with_unusual_names(repo):
    path = repo.root / "ruskin/tablé \n.json"
    path.write_text("1")
    before = repo.fingerprint("")
    path.write_text("2")
    assert repo.fingerprint("") != before


def test_extensions_count_in_a_checkout_below_a_build_folder(repo, tmp_path):
    root = tmp_path / "build" / "repo"
    shutil.copytree(repo.root, root)
    before = repo.files_digest(root, root)
    (root / "ruskin/_ext.so").write_bytes(b"1")
    assert repo.files_digest(root, root) != before


def test_works_without_nvidia_smi_and_systemd_run(repo, monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert repo.gpu_name() == "" and repo.smi() == "" and not repo.can_cap()
    assert repo.fingerprint("")


@pytest.mark.parametrize("nohup", [False, True])
def test_a_killed_gate_stops_its_tests(repo, monkeypatch, tmp_path, nohup):
    (tmp_path / "bin").mkdir()
    smi = tmp_path / "bin/nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$*" in *query-gpu*) echo GPU;; esac\n')
    smi.chmod(0o755)
    script = repo.root / "scripts/gate.py"
    script.write_text(script.read_text().replace('Path("/tmp")', f"Path({str(tmp_path)!r})").replace(
        "def free_ram_gb() -> float:\n", "def free_ram_gb() -> float:\n    return 64.0\n"))
    (repo.root / "tests/test_a.py").write_text(
        f"import os, time\n\n\ndef test_slow():\n    open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))\n    time.sleep(60)\n")
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    gate = subprocess.Popen([sys.executable, str(script), "merge", "--max-ram-gb", "0"], env=env, stdout=subprocess.DEVNULL,
                            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN if nohup else signal.SIG_DFL))
    pid, deadline = tmp_path / "pid", time.time() + 60
    while not (pid.is_file() and pid.read_text()) and gate.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    child = int(pid.read_text())
    gate.send_signal(signal.SIGHUP)
    if nohup:  # closing the terminal must not stop it
        time.sleep(1)
        assert gate.poll() is None
        gate.send_signal(signal.SIGTERM)
    assert gate.wait(40) == 128 + (signal.SIGTERM if nohup else signal.SIGHUP)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_failures_are_split_into_new_and_old_and_still_fail(repo):
    (repo.root / "tests/test_a.py").write_text(
        "def test_ok():\n    assert False\n\n\ndef test_old():\n    assert False\n\n\ndef test_added():\n    assert False\n")
    status, detail, items = _gate(repo).pytest("all-tests", ["tests"], 2)
    assert status == "FAIL" and "2 NEW, 1 also fail on main" in detail
    assert items == ["NEW  tests/test_a.py::test_added", "NEW  tests/test_a.py::test_ok", "old  tests/test_a.py::test_old"]


HARNESS_TEST = """import json, os, pytest
from ruskin import BAD, KNOWN

class HarnessFailure(AssertionError):
    pass

def check(case):
    if case["n"] not in KNOWN:
        raise KeyError(case["n"])
    if case["n"] in BAD:
        raise HarnessFailure(f"bad\\n  reproduce: HARNESS_REPLAY='{json.dumps(case)}' pytest")

@pytest.mark.parametrize("name", ["k"])
def test_fuzz(name):
    check({"n": BAD[-1]})

def test_replay():
    if not os.environ.get("HARNESS_REPLAY"):
        pytest.skip("no case")
    check(json.loads(os.environ["HARNESS_REPLAY"]))
"""


def _harness(repo, base: str, work: str):
    """The package on the base branch and in the working tree, next to a harness that fails for the cases in BAD."""
    git = ["git", "-C", str(repo.root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    (repo.root / "tests/harness").mkdir()
    (repo.root / repo.HARNESS).write_text(HARNESS_TEST)
    (repo.root / "ruskin/__init__.py").write_text(base)
    for cmd in (["add", "-A"], ["commit", "-qm", "harness"], ["branch", "-f", "main"]):
        subprocess.run([*git, *cmd], check=True)
    (repo.root / "ruskin/__init__.py").write_text(work)


@pytest.mark.parametrize("known, bad, verdict", [
    ("[1]", "[1]", "0 NEW, 1 also"),
    ("[1, 2]", "[1, 2]", "1 NEW, 0 also"),  # the same test, failing for another case
    ("[1, 3]", "[1, 3]", "1 NEW, 0 also"),  # a kernel that the base does not have and cannot replay
])
def test_fuzz_failures_are_compared_by_case_not_by_test_name(repo, known, bad, verdict):
    base_known = "[1, 2]"
    _harness(repo, f"KNOWN = {base_known}\nBAD = [1]\n", f"KNOWN = {known}\nBAD = {bad}\nY = 1\n")
    status, detail, _ = _gate(repo).pytest("fuzz", ["tests/harness"], 2)
    assert status == "FAIL" and verdict in detail


def test_a_base_failure_is_not_remembered(repo, monkeypatch, tmp_path):
    """A hiccup on the base must not make a later bug in the same test look old."""
    flag = tmp_path / "hiccup"
    flag.touch()
    (repo.root / "tests/test_a.py").write_text(
        f"import os\nimport ruskin\n\n\ndef test_ok():\n    assert ruskin.X == 1 and not os.path.exists({str(flag)!r})\n")
    git = ["git", "-C", str(repo.root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-qam", "t"], check=True)
    subprocess.run([*git, "branch", "-f", "main"], check=True)
    (repo.root / "ruskin/__init__.py").write_text("X = 2\n")
    assert "0 NEW, 1 also" in _gate(repo).pytest("all-tests", ["tests"], 2)[1]
    flag.unlink()
    assert "1 NEW, 0 also" in _gate(repo).pytest("all-tests", ["tests"], 2)[1]


def test_running_out_of_memory_on_the_base_does_not_make_a_failure_old(repo):
    (repo.root / "tests/test_a.py").write_text("import ruskin\n\n\ndef test_ok():\n    ruskin.go()\n")
    (repo.root / "ruskin/__init__.py").write_text("def go():\n    raise RuntimeError('CUDA out of memory')\n")
    git = ["git", "-C", str(repo.root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-qam", "t"], check=True)
    subprocess.run([*git, "branch", "-f", "main"], check=True)
    (repo.root / "ruskin/__init__.py").write_text("def go():\n    assert False\n")
    assert "1 NEW, 0 also" in _gate(repo).pytest("all-tests", ["tests"], 2)[1]


def test_compile_cache_outlives_a_reboot(repo, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    assert Path(repo.child_env()["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(repo.STORE)


@pytest.mark.parametrize("infer", [True, False])
def test_released_kernels_do_not_stand_in_for_the_source(repo, monkeypatch, infer):
    monkeypatch.delenv("FREETOKEN_DISABLE_KERNEL_CACHE", raising=False)
    monkeypatch.setattr(repo, "INFER", infer)
    assert repo.child_env().get("FREETOKEN_DISABLE_KERNEL_CACHE") == ("1" if infer else None)


def test_lock_status_names_the_holder(repo, monkeypatch, tmp_path):
    import fcntl
    monkeypatch.setattr(repo, "LOCK", tmp_path / "lock")
    assert repo.lock_status() == ""
    with open(repo.LOCK, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert "other than the gate" in repo.lock_status()
        f.write(json.dumps(dict(repo="ruskin", level="merge", path="/x", pid=os.getpid(), start=time.time() - 120)))
        f.flush()
        repo.save(repo.STORE / "minutes-ruskin-merge.json", [6.0, 45.0, 6.3])
        assert "ruskin merge gate in /x" in repo.lock_status() and "2 min in, usually takes 6 min" in repo.lock_status()


@pytest.mark.parametrize("value", ["relmodels", "relmodels/m.gguf"])
def test_a_relative_model_setting_counts(repo, monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)  # the steps run in the repo, wherever the gate was started
    (repo.root / "relmodels").mkdir()
    (repo.root / "relmodels/m.gguf").write_bytes(b"1")
    monkeypatch.setenv("FREETOKEN_X_MODEL", value)
    before = repo.models_digest("")
    (repo.root / "relmodels/m.gguf").write_bytes(b"22")
    assert repo.models_digest("") != before


@pytest.mark.parametrize("value", ["x" * 5000, "~nosuchuser/x", "a\0b"])
def test_a_setting_that_is_no_path_is_ignored(repo, value):
    assert repo.as_path(value) is None


def test_a_model_in_the_home_folder_counts_its_shards_without_walking_home(repo, monkeypatch, tmp_path):
    for n in "12":
        (tmp_path / f"m-{n}.gguf").write_bytes(b"1")
    monkeypatch.setenv("HOME", str(tmp_path))
    walked = []
    monkeypatch.setattr(repo.os, "walk", lambda top: walked.append(Path(top)) or iter(()))
    before = repo.models_digest(str(tmp_path / "m-1.gguf"))
    (tmp_path / "m-2.gguf").write_bytes(b"22")
    assert repo.models_digest(str(tmp_path / "m-1.gguf")) != before and tmp_path not in walked


def test_the_files_next_to_a_linked_model_count(repo, tmp_path):
    for d in ("a", "b", "links"):
        (tmp_path / d).mkdir()
    for d, n in (("a", "m-1.gguf"), ("b", "m-2.gguf")):
        (tmp_path / d / n).write_bytes(b"1")
        (tmp_path / "links" / n).symlink_to(tmp_path / d / n)
    seen = [repo.models_digest(str(tmp_path / "links/m-1.gguf"))]
    (tmp_path / "b/m-2.gguf").write_bytes(b"22")
    seen.append(repo.models_digest(str(tmp_path / "links/m-1.gguf")))
    (tmp_path / "links/mmproj.gguf").write_bytes(b"1")
    seen.append(repo.models_digest(str(tmp_path / "links/m-1.gguf")))
    assert len(set(seen)) == 3


def test_an_empty_or_root_setting_does_not_walk_the_disk(repo, monkeypatch):
    walked = []
    monkeypatch.setattr(repo.os, "walk", lambda top: walked.append(str(top)) or iter(()))
    repo.models_digest("")
    usual = list(walked)
    for value in ("", "/", "//", "/.", "~", "~/", "1"):
        monkeypatch.setenv("RUSKIN_X", value)
        walked.clear()
        repo.models_digest("")
        assert walked == usual, value
