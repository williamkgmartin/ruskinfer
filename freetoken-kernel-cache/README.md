# freetoken-kernel-cache

`freetoken-kernel-cache` is a companion wheel for `ruskin-infer` (and upstream `freetoken`). It ships prebuilt
TVM FFI kernel shared libraries so common runtime paths can load `.so` files
directly instead of compiling with nvcc on first use.

## Build Both Wheels

Use the top-level helper to build the runtime wheel and the matching kernel-cache
wheel in one command:

```bash
scripts/build-release-wheels.sh
```

By default, artifacts are written to `dist/`:

```text
dist/ruskin_infer-<version>-cp312-cp312-linux_x86_64.whl
dist/freetoken_kernel_cache-<version>+cu130-py3-none-linux_x86_64.whl
```

Useful knobs:

```bash
FREETOKEN_BUILD_OUT_DIR=/tmp/freetoken-dist \
FREETOKEN_BUILD_PYTHON=.venv/bin/python \
scripts/build-release-wheels.sh
```

To build only a subset of the cache for quick checks:

```bash
FREETOKEN_KERNEL_CACHE_SPECS=freetoken__store_1024_128_1_false \
scripts/build-release-wheels.sh
```

## Wheel Contents

The cache wheel contains one directory per kernel:

```text
freetoken_kernel_cache/
  jit_cache/
    freetoken__store_1024_128_1_false/
      freetoken__store_1024_128_1_false.so
```

At runtime, `freetoken.kernel.utils.load_jit()` and `load_aot()` look for
`freetoken_kernel_cache.get_jit_cache_dir()` and load
`<jit_cache>/<kernel_name>/<kernel_name>.so` before falling back to JIT.

## Install

Install the kernel cache wheel alongside `ruskin-infer`:

```bash
uv pip install dist/freetoken_kernel_cache-*.whl
```

For release validation, disable runtime JIT:

```bash
FREETOKEN_DISABLE_JIT=1 ruskin-infer serve <path>
```

With this flag, any cache miss fails immediately instead of compiling at runtime.
