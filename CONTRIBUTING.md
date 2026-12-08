# Contributing to ruskin-infer

Thank you for contributing to **ruskin-infer** (a low-VRAM MoE + GGUF LoRA fork of FreeToken paired with [ruskin](https://github.com/williamkgmartin/ruskin)).

## Development Setup

```bash
git clone https://github.com/williamkgmartin/ruskin-infer.git
cd ruskin-infer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 "torch>=2.14,<2.15"
uv pip install "setuptools>=77" wheel ninja
RUSKIN_NATIVE_ARCH=1 uv pip install --no-build-isolation -e ".[dev,accel]"
```

## Running Tests

```bash
pytest -v tests/test_ruskin_infer.py
```
