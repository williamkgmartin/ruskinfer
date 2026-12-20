#!/usr/bin/env bash
# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
#
# Build the release wheels inside the pytorch manylinux_2_28 CUDA container, so the
# shipped .so get a glibc 2.28 floor (the same floor as torch's own cu130 wheels)
# instead of inheriting whatever glibc the build host runs.
#
# Host usage (CI runner or a dev machine with docker):
#   scripts/ci/manylinux-build.sh
#
# The script re-execs itself inside the container; everything below the
# FT_IN_CONTAINER guard runs in the container as root.
#
# Environment (host side):
#   FT_CUDA_TAG        PyTorch CUDA wheel tag (default: cu130; supports cu126)
#   FT_BUILDER_IMAGE   builder image (auto-selected from FT_CUDA_TAG when unset:
#                      cu130 -> pytorch/manylinux2_28-builder:cuda13.0,
#                      cu126 -> pytorch/manylinux2_28-builder:cuda12.6)
#   FT_CI_CACHE_DIR    persistent cache dir on the host, holds the uv binary and
#                      uv's package cache across builds (default: ~/.cache/freetoken-ci)
#   FT_OUT_DIR         host dir that receives the wheels (default: <repo>/dist)
#   FT_PYTHON_MATRIX   space-separated cp tags to build the runtime wheel for
#                      (default: cp312 -- the nightly/Desktop channel is cp312-only;
#                      the release lane passes "cp311 cp312 cp313")
#   FT_MANYLINUX_RETAG retag runtime wheels linux_x86_64 -> detected manylinux (default: 0).
#                      Release/PyPI lane only: shipped Desktops resolve the beta
#                      release's assets (copied from nightly) by name and expect linux_x86_64.
#   RUSKIN_PTX_NVCC    optional nvcc path for `_cpu_moe`'s compute_75 PTX kernels (when
#                      retagging inside a cu130 builder and unset, installs nvcc 12.4 so
#                      emitted PTX `.version <= 8.4` runs on r550+ WSL2 drivers).
#   FREETOKEN_BUILD_NO_STAMP / _RELEASE / _DEV_STAMP / _STRIP / _SKIP_KERNEL_CACHE and
#   FREETOKEN_KERNEL_CACHE_* are forwarded into the container. Other
#   FREETOKEN_BUILD_* vars are NOT: _CLEAN is set by this script per matrix
#   iteration, and the rest (_KEEP_TEMP, _NO_ISOLATION, _OUT_DIR, ...) only
#   make sense when driving build-release-wheels.sh directly.
set -euo pipefail

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }

if [[ -z "${FT_IN_CONTAINER:-}" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
  CUDA_TAG="${FT_CUDA_TAG:-cu130}"
  if [[ -n "${FT_BUILDER_IMAGE:-}" ]]; then
    IMAGE="$FT_BUILDER_IMAGE"
  elif [[ "$CUDA_TAG" == cu12* ]]; then
    IMAGE="pytorch/manylinux2_28-builder:cuda12.6"
  else
    IMAGE="pytorch/manylinux2_28-builder:cuda13.0"
  fi
  CACHE_DIR="${FT_CI_CACHE_DIR:-$HOME/.cache/freetoken-ci}"
  OUT_DIR="${FT_OUT_DIR:-$ROOT/dist}"
  mkdir -p "$CACHE_DIR" "$OUT_DIR"

  say "building in $IMAGE (torch $CUDA_TAG)"
  exec docker run --rm \
    -e FT_IN_CONTAINER=1 \
    -e FT_CUDA_TAG="$CUDA_TAG" \
    -e FT_HOST_UID="$(id -u)" \
    -e FT_HOST_GID="$(id -g)" \
    -e FREETOKEN_BUILD_NO_STAMP="${FREETOKEN_BUILD_NO_STAMP:-}" \
    -e FREETOKEN_BUILD_RELEASE="${FREETOKEN_BUILD_RELEASE:-}" \
    -e FREETOKEN_BUILD_DEV_STAMP="${FREETOKEN_BUILD_DEV_STAMP:-}" \
    -e FREETOKEN_BUILD_STRIP="${FREETOKEN_BUILD_STRIP:-}" \
    -e FREETOKEN_BUILD_SKIP_KERNEL_CACHE="${FREETOKEN_BUILD_SKIP_KERNEL_CACHE:-}" \
    -e FREETOKEN_KERNEL_CACHE_SPECS="${FREETOKEN_KERNEL_CACHE_SPECS:-}" \
    -e FREETOKEN_KERNEL_CACHE_ARCHES="${FREETOKEN_KERNEL_CACHE_ARCHES:-}" \
    -e FREETOKEN_KERNEL_CACHE_JOBS="${FREETOKEN_KERNEL_CACHE_JOBS:-}" \
    -e FREETOKEN_KERNEL_CACHE_VERBOSE="${FREETOKEN_KERNEL_CACHE_VERBOSE:-}" \
    -e RUSKIN_PTX_NVCC="${RUSKIN_PTX_NVCC:-}" \
    -e FT_PYTHON_MATRIX="${FT_PYTHON_MATRIX:-}" \
    -e FT_MANYLINUX_RETAG="${FT_MANYLINUX_RETAG:-}" \
    -v "$ROOT:/workspace" \
    -v "$CACHE_DIR:/ci-cache" \
    -v "$OUT_DIR:/ci-out" \
    -w /workspace \
    "$IMAGE" bash scripts/ci/manylinux-build.sh
fi

# ---------------- inside the container (root) ----------------

# The mounted repo belongs to the host user; git refuses to touch it from root
# without this (and the version stamp both reads and restores via git).
git config --global --add safe.directory /workspace

# Wheels and the stamp-restored version.py are written as root into host-owned
# dirs; hand them back to the host user even when the build dies mid-way.
restore_ownership() {
  chown -R "$FT_HOST_UID:$FT_HOST_GID" /ci-out 2>/dev/null || true
  chown "$FT_HOST_UID:$FT_HOST_GID" \
    /workspace/python/freetoken/version.py /workspace/.git/index 2>/dev/null || true
}
trap restore_ownership EXIT

export PATH="/ci-cache/bin:$PATH"
if [[ ! -x /ci-cache/bin/uv ]]; then
  say "installing uv into the persistent cache"
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/ci-cache/bin sh -s -- --quiet
fi
export UV_CACHE_DIR=/ci-cache/uv

CUDA_TAG="${FT_CUDA_TAG:-cu130}"
MATRIX="${FT_PYTHON_MATRIX:-cp312}"
RETAG="${FT_MANYLINUX_RETAG:-0}"
SKIP_KC_GLOBAL="${FREETOKEN_BUILD_SKIP_KERNEL_CACHE:-0}"

# For PyPI runtime wheels, compile `_cpu_moe`'s tiny compute_75 PTX kernels with nvcc 12.4
# so emitted PTX (.version <= 8.4) loads on r550+ WSL2 drivers as well as r580+ CUDA 13 drivers.
if [[ -z "${RUSKIN_PTX_NVCC:-}" ]] && [[ "$CUDA_TAG" == cu13* ]]; then
  case " 1 true yes on " in *" $(printf '%s' "$RETAG" | tr '[:upper:]' '[:lower:]') "*)
    say "installing nvcc 12.4 into /tmp/ptx-nvcc-venv for r550+-compatible PTX"
    uv venv --quiet --python /opt/python/cp312-cp312/bin/python /tmp/ptx-nvcc-venv
    uv pip install --quiet --python /tmp/ptx-nvcc-venv/bin/python \
      "nvidia-cuda-nvcc-cu12==12.4.*" "nvidia-cuda-runtime-cu12==12.4.*"
    PTX_NVCC="$(find /tmp/ptx-nvcc-venv/lib -path '*/nvidia/cuda_nvcc/bin/nvcc' | head -1)"
    [[ -x "$PTX_NVCC" ]] || { echo "failed to locate nvcc 12.4 in /tmp/ptx-nvcc-venv" >&2; exit 1; }
    export RUSKIN_PTX_NVCC="$PTX_NVCC"
    ;;
  esac
fi

export FREETOKEN_BUILD_OUT_DIR=/ci-out
# One clean here instead of per-invocation: with several interpreters, each
# build-release-wheels.sh run would otherwise wipe the previous ABI's wheel.
rm -f /ci-out/ruskinfer-*.whl /ci-out/freetoken_kernel_cache-*.whl /ci-out/freetoken-kernel-cache-*.whl
export FREETOKEN_BUILD_CLEAN=0

# Build venvs are throwaway (recreated per build from the warm uv cache) so stale
# build deps can never linger; only the cache dir persists across builds.
first=1
for cptag in $MATRIX; do
  PYBIN="/opt/python/${cptag}-${cptag}/bin/python"
  [[ -x "$PYBIN" ]] || { echo "no such interpreter in the builder image: $PYBIN" >&2; exit 1; }
  VENV="/tmp/build-venv-$cptag"
  say "creating build venv ($cptag, $CUDA_TAG)"
  uv venv --quiet --python "$PYBIN" "$VENV"
  uv pip install --quiet --python "$VENV/bin/python" \
    --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" "torch>=2.14,<2.15"
  uv pip install --quiet --python "$VENV/bin/python" \
    "setuptools>=77" wheel ninja "apache-tvm-ffi==0.1.13.post3"

  export FREETOKEN_BUILD_PYTHON="$VENV/bin/python"
  if [[ "$SKIP_KC_GLOBAL" == "1" || "$SKIP_KC_GLOBAL" == "true" ]]; then
    export FREETOKEN_BUILD_SKIP_KERNEL_CACHE=1
  else
    # The kernel-cache wheel is py3-none: build it once, with the first interpreter.
    export FREETOKEN_BUILD_SKIP_KERNEL_CACHE="$((1 - first))"
  fi
  first=0
  # No exec: the ownership trap above must still fire after the build returns.
  bash scripts/build-release-wheels.sh
done

# Release/PyPI lane only (see the header note on FT_MANYLINUX_RETAG). The glob
# leaves the kernel-cache wheel alone: freetoken_kernel_cache-* does not match ruskinfer-*.
case " 1 true yes on " in *" $(printf '%s' "$RETAG" | tr '[:upper:]' '[:lower:]') "*)
  say "retagging runtime wheels to their detected manylinux policy"
  uv pip install --quiet --python "$VENV/bin/python" "auditwheel==6.6.0"
  found=0
  for whl in /ci-out/ruskinfer-*linux_x86_64.whl; do
    [[ -e "$whl" ]] || continue
    "$VENV/bin/python" scripts/ci/retag-manylinux.py "$whl"
    found=1
  done
  [[ "$found" == 1 ]] || { echo "FT_MANYLINUX_RETAG set but no linux_x86_64 runtime wheels in /ci-out" >&2; exit 1; }

  # Mandatory gate: runtime wheels must NOT hard-link libcudart.so.* or libtorch_cuda.so.
  say "verifying runtime wheels have zero libcudart.so.* / libtorch_cuda.so NEEDED entries"
  "$VENV/bin/python" - <<'PY'
import pathlib, subprocess, sys, tempfile, zipfile, re

bad = []
for whl in sorted(pathlib.Path("/ci-out").glob("ruskinfer-*.whl")):
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(whl) as zf:
            zf.extractall(td)
        for so in sorted(pathlib.Path(td).rglob("*.so")):
            out = subprocess.check_output(["readelf", "-d", str(so)], text=True)
            for line in out.splitlines():
                if "(NEEDED)" in line and re.search(r"libcudart\.so\.\d+|libtorch_cuda\.so", line):
                    bad.append(f"{whl.name}: {so.name}: {line.strip()}")
if bad:
    print("ERROR: forbidden CUDA linkage in runtime wheel(s):", file=sys.stderr)
    for item in bad:
        print(" ", item, file=sys.stderr)
    sys.exit(1)
print("OK: all runtime wheel .so files are CUDA-major-agnostic")
PY
  ;;
esac
