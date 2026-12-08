# Contributing to ruskin-infer

Thank you for contributing to **ruskin-infer** (a low-VRAM MoE + GGUF LoRA fork of FreeToken paired with [ruskin](https://github.com/williamkgmartin/ruskin)).

## Development Setup

```bash
git clone https://github.com/williamkgmartin/ruskin-infer.git
cd ruskin-infer
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,accel]"
```

## Running Tests

```bash
pytest -v tests/test_ruskin_infer.py
```
