"""scripts/gate.py must not report a pass it did not earn: reuse, left-out tests and comparison with the base commit."""
import argparse
import importlib.util
import json
import subprocess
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
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    spec = importlib.util.spec_from_file_location("gate_under_test", root / "scripts" / "gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    monkeypatch.setattr(gate, "gpu_jobs", lambda: [])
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


@pytest.mark.parametrize("options, status", [("--deselect=tests/test_a.py::test_old", "NOT RUN"), ("-k ok", "NOT RUN"),
                                             ("-kok", "NOT RUN"), ("--ignore=tests/none -k ok", "NOT RUN")])
def test_left_out_tests_are_not_a_pass(repo, monkeypatch, options, status):
    monkeypatch.setenv("PYTEST_ADDOPTS", options)
    assert _gate(repo).pytest("all-tests", ["tests"], 2)[0] == status


def test_harmless_pytest_options_still_pass(repo, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "--color=no -p no:cacheprovider")
    assert _gate(repo).pytest("all-tests", ["tests/test_a.py::test_ok"], 2)[0] == "pass"


def test_failures_are_split_into_new_and_old_and_still_fail(repo):
    (repo.root / "tests/test_a.py").write_text(
        "def test_ok():\n    assert False\n\n\ndef test_old():\n    assert False\n\n\ndef test_added():\n    assert False\n")
    status, detail, items = _gate(repo).pytest("all-tests", ["tests"], 2)
    assert status == "FAIL" and "2 NEW, 1 also fail on main" in detail
    assert items == ["NEW  tests/test_a.py::test_added", "NEW  tests/test_a.py::test_ok", "old  tests/test_a.py::test_old"]


HARNESS_TEST = """import json, os, pytest
from ruskin import BAD

def check(case):
    assert case["n"] not in BAD, f"bad\\n  reproduce: HARNESS_REPLAY='{json.dumps(case)}' pytest"

@pytest.mark.parametrize("name", ["k"])
def test_fuzz(name):
    check({"n": BAD[-1]})

def test_replay():
    if not os.environ.get("HARNESS_REPLAY"):
        pytest.skip("no case")
    check(json.loads(os.environ["HARNESS_REPLAY"]))
"""


@pytest.mark.parametrize("bad, verdict", [("[1]", "0 NEW, 1 also"), ("[1, 2]", "1 NEW, 0 also")])
def test_fuzz_failures_are_compared_by_case_not_by_test_name(repo, bad, verdict):
    """The base fails test_fuzz with case 1. The same test failing with case 2 is a new bug."""
    git = ["git", "-C", str(repo.root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    (repo.root / "tests/harness").mkdir()
    (repo.root / repo.HARNESS).write_text(HARNESS_TEST)
    (repo.root / "ruskin/__init__.py").write_text("BAD = [1]\n")
    for cmd in (["add", "-A"], ["commit", "-qm", "harness"], ["branch", "-f", "main"]):
        subprocess.run([*git, *cmd], check=True)
    (repo.root / "ruskin/__init__.py").write_text(f"BAD = {bad}\nY = 1\n")
    status, detail, _ = _gate(repo).pytest("fuzz", ["tests/harness"], 2)
    assert status == "FAIL" and verdict in detail


def test_compile_cache_outlives_a_reboot(repo, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    assert Path(repo.child_env()["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(repo.STORE)


def test_lock_status_names_the_holder(repo, monkeypatch, tmp_path):
    import fcntl
    import os
    monkeypatch.setattr(repo, "LOCK", tmp_path / "lock")
    assert repo.lock_status() == ""
    with open(repo.LOCK, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert "other than the gate" in repo.lock_status()
        f.write(json.dumps(dict(repo="ruskin", level="merge", path="/x", pid=os.getpid(), start=time.time() - 120)))
        f.flush()
        repo.save(repo.STORE / "minutes-ruskin-merge.json", [6.0, 45.0, 6.3])
        assert "ruskin merge gate in /x" in repo.lock_status() and "2 min in, usually takes 6 min" in repo.lock_status()
