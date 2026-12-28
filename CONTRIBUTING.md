# Contributing to RuskInfer

Thank you for contributing to **RuskInfer** (`ruskinfer`), a low-VRAM MoE + GGUF LoRA fork of FreeToken paired with [Ruskin](https://github.com/williamkgmartin/ruskin).

## Development Setup

```bash
git clone https://github.com/williamkgmartin/ruskinfer.git
cd ruskinfer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 "torch>=2.14,<2.15"
uv pip install "setuptools>=77" wheel ninja
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation -e ".[dev,accel]"
```

## Running Tests

```bash
pytest -v tests/test_ruskinfer.py
```

**The gate** runs everything hosted CI cannot (it has no GPU): GPU tests, the kernel fuzzer and a real model. Run `quick` while working and `merge` before asking for a merge:
```bash
python scripts/gate.py quick
GATE_MODEL=/path/to/model.gguf python scripts/gate.py merge
```
