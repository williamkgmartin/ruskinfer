"""Checkouts with identical kernel sources share one compiled build; an edited source never reuses an old one."""

import shutil

import pytest

from freetoken.kernel import utils


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """``use(name)`` points the loader at a checkout of its own, as a new process there would be."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path / "builds"))
    monkeypatch.setenv(utils.DISABLE_KERNEL_CACHE_ENV, "1")
    monkeypatch.delenv(utils.DISABLE_SHARED_SRC_ENV, raising=False)
    original = utils.KERNEL_PATH

    def use(name: str, installed: bool = False):
        csrc = tmp_path / name / "python" / "freetoken" / "kernel" / "csrc"
        if not csrc.exists():
            shutil.copytree(original, csrc)
            if not installed:
                (tmp_path / name / "pyproject.toml").touch()
        monkeypatch.setattr(utils, "KERNEL_PATH", csrc)
        monkeypatch.setattr(utils, "DEFAULT_INCLUDE", [str(csrc / "include")])
        utils._shared_csrc.cache_clear()
        return csrc

    yield use
    utils._shared_csrc.cache_clear()


def _paths(csrc):
    ggml = [str(csrc / "ggml" / "freetoken" / "ggml_ops.cu"), str(csrc / "include"), str(csrc / "ggml" / "src")]
    core = [str(csrc / "src" / "radix.cpp"), str(csrc / "include")]
    return utils._build_paths(ggml, None), utils._build_paths(core, None)


def test_identical_checkouts_get_the_same_paths(checkout):
    a, b = _paths(checkout("a")), _paths(checkout("b"))
    assert a == b
    assert not any("/a/" in p or "/b/" in p for p in a[0] + a[1])


@pytest.mark.parametrize("edited, ggml_changes, core_changes", [
    ("ggml/ggml-cuda/mmq.cuh", True, False),
    ("ggml/include/ggml.h", True, False),
    ("src/radix.cpp", False, True),
    ("jit/index.cu", False, True),
    ("include/freetoken/utils.h", True, True),
])
def test_an_edit_changes_the_paths_of_the_kernels_that_can_see_it(checkout, edited, ggml_changes, core_changes):
    before = _paths(checkout("a"))
    csrc = checkout("b")
    with open(csrc / edited, "a") as f:
        f.write("\n// edited\n")
    after = _paths(csrc)
    assert (before[0] != after[0], before[1] != after[1]) == (ggml_changes, core_changes)
    assert all("edited" not in open(p).read() for p in before[0][:1] + before[1][:1])


def test_a_damaged_shared_copy_is_not_used(checkout):
    csrc = checkout("a")
    shared = _paths(csrc)[1][0]
    (path := utils.pathlib.Path(shared)).chmod(0o644)
    path.write_text(path.read_text() + "\n// damaged\n")
    utils._shared_csrc.cache_clear()
    assert _paths(csrc)[1][0] == str((csrc / "src" / "radix.cpp").resolve())


def test_sources_stay_in_place_when_not_shared(checkout, monkeypatch, tmp_path):
    csrc = checkout("a")
    inside = [str(csrc / "src" / "radix.cpp")]
    assert utils._build_paths(inside, str(tmp_path / "out")) == inside  # release builds name their own directory
    monkeypatch.setenv(utils.DISABLE_SHARED_SRC_ENV, "1")
    utils._shared_csrc.cache_clear()
    assert utils._build_paths(inside, None) == inside
    monkeypatch.delenv(utils.DISABLE_SHARED_SRC_ENV)
    csrc = checkout("site-packages", installed=True)
    inside = [str(csrc / "src" / "radix.cpp")]
    assert utils._build_paths(inside, None) == inside


def test_second_checkout_loads_the_first_ones_build_and_an_edit_rebuilds(checkout, tmp_path):
    """The real compiler, on the CPU kernel that needs no GPU."""
    def build(name):
        csrc = checkout(name)
        utils.load_aot("test_tensor", cpp_files=["tensor.cpp"])
        return csrc, {p: p.stat().st_mtime_ns for p in (tmp_path / "builds").rglob("*.so")}

    _, first = build("a")
    csrc, second = build("b")
    assert len(first) == 1 and second == first
    with open(csrc / "src" / "tensor.cpp", "a") as f:
        f.write("\n// edited\n")
    _, third = build("b")
    assert len(third) == 2 and first.items() <= third.items()
