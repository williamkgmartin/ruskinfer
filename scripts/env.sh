#!/usr/bin/env bash
# Source me (don't execute):  source scripts/env.sh [path/to/venv]
# Activates the venv and, if it holds a pip-installed CUDA toolkit
# (nvidia-cuda-nvcc), points CUDA_HOME/PATH/CPATH at it so kernel builds and
# FlashInfer's JIT use a toolkit that matches torch rather than the system nvcc.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_venv="${1:-}"
if [ -z "$_venv" ]; then
  for _c in "$_here/../.venv" "$_here/../../.venv"; do
    [ -f "$_c/bin/activate" ] && _venv="$(cd "$_c" && pwd)" && break
  done
fi
if [ -z "$_venv" ] || [ ! -f "$_venv/bin/activate" ]; then
  echo "env.sh: no .venv found; pass its path or run 'uv venv' first" >&2
  return 1 2>/dev/null || exit 1
fi
. "$_venv/bin/activate"
for _cu in "$_venv"/lib/python*/site-packages/nvidia/cu*; do
  if [ -x "$_cu/bin/nvcc" ]; then
    export CUDA_HOME="$_cu" CPATH="$_cu/include${CPATH:+:$CPATH}"
    export PATH="$_cu/bin:$PATH"
    break
  fi
done
unset _here _venv _c _cu
echo "venv: $VIRTUAL_ENV  nvcc: $(command -v nvcc || echo none)"
