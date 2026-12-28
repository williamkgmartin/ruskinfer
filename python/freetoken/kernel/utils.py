# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
from __future__ import annotations

import contextlib
import importlib
import os
import pathlib
import re
from functools import cache
from typing import TYPE_CHECKING, Iterator, List, NamedTuple, Tuple, TypeAlias, Union

if TYPE_CHECKING:
    from tvm_ffi import Module

KERNEL_PATH = pathlib.Path(__file__).parent / "csrc"
KERNEL_CACHE_PACKAGE = "freetoken_kernel_cache"
KERNEL_CACHE_DIR_ENV = "FREETOKEN_KERNEL_CACHE_DIR"
DISABLE_KERNEL_CACHE_ENV = "FREETOKEN_DISABLE_KERNEL_CACHE"
DISABLE_KERNEL_CACHE_VERSION_CHECK_ENV = "FREETOKEN_DISABLE_KERNEL_CACHE_VERSION_CHECK"
DISABLE_JIT_ENV = "FREETOKEN_DISABLE_JIT"
DISABLE_SHARED_SRC_ENV = "FREETOKEN_DISABLE_SHARED_KERNEL_SRC"
_TRUE_VALUES = {"1", "true", "yes", "on"}
DEFAULT_INCLUDE = [str(KERNEL_PATH / "include")]
DEFAULT_CFLAGS = ["-std=c++20", "-O3"]
DEFAULT_CUDA_CFLAGS = ["-std=c++20", "-O3", "--expt-relaxed-constexpr"]
DEFAULT_HIP_CFLAGS = ["-std=c++20", "-O3"]
DEFAULT_LDFLAGS = []


CUDA_ARCH_LIST_ENV = "TVM_FFI_CUDA_ARCH_LIST"
ROCM_ARCH_LIST_ENV = "TVM_FFI_ROCM_ARCH_LIST"


def _is_rocm() -> bool:
    import torch

    return getattr(torch.version, "hip", None) is not None


def _cuda_arch_list() -> List[str]:
    """Archs a CUDA build targets: the AOT build's TVM_FFI_CUDA_ARCH_LIST, else the GPU this process is bound to."""
    arch_list = os.getenv(CUDA_ARCH_LIST_ENV, "").split()
    if arch_list:
        return arch_list
    import torch

    if not torch.cuda.is_available():
        return []
    major, minor = torch.cuda.get_device_capability()
    return [f"{major}.{minor}"]


def _rocm_arch_list() -> List[str]:
    """The single ROCm GPU this process is bound to, or an explicit cross-compile target."""
    from freetoken.utils.arch import get_rocm_gfx_arch

    arch = get_rocm_gfx_arch()
    if arch is None:
        raise RuntimeError(
            "Could not determine the bound ROCm GPU architecture; select a visible GPU "
            "or set FREETOKEN_ROCM_ARCH for cross-compilation"
        )
    return [arch]


@contextlib.contextmanager
def _pin_tvm_ffi_arch_ctx(arch_list: List[str], env_var: str) -> Iterator[None]:
    """Pin tvm-ffi to the resolved targets for one build, then restore the caller's environment."""
    if not arch_list:
        yield
        return
    old_arch_list = os.environ.get(env_var)
    os.environ[env_var] = " ".join(arch_list)
    try:
        yield
    finally:
        if old_arch_list is None:
            os.environ.pop(env_var, None)
        else:
            os.environ[env_var] = old_arch_list


def _cuda_cflags(extra: List[str], arch_list: List[str]) -> List[str]:
    """CUDA nvcc flags for a kernel build. tvm-ffi emits one SASS cubin per arch in ``arch_list`` and no PTX, so add the PTX of the highest arch: a GPU newer than every listed arch still runs through the driver's PTX JIT. This flag also carries the arch into tvm-ffi's build hash, which skips tvm-ffi's own -gencode, so GPUs of different archs never share a cached .so."""
    flags = DEFAULT_CUDA_CFLAGS + extra
    if arch_list:
        def _rank(a: str) -> int:
            major, minor = a.rstrip("a").split(".")
            return int(major) * 100 + int(minor)

        cc = max(arch_list, key=_rank).rstrip("a").replace(".", "")
        flags = flags + [f"-gencode=arch=compute_{cc},code=compute_{cc}"]
    return flags


def _hip_cflags(extra: List[str], arch_list: List[str]) -> List[str]:
    """HIP flags for a kernel build on ROCm."""
    # TODO(ROCm): Triton autotune configs need RDNA-specific tuning (wave count, LDS size).
    return DEFAULT_HIP_CFLAGS + extra + [f"--offload-arch={arch}" for arch in arch_list]


@cache
def _rocm_link_flags() -> List[str]:
    """Make ROCm's runtime library discoverable to JIT link commands.

    Traditional ROCm installs provide ``libamdhip64.so`` under ``$ROCM_HOME/lib``.
    ROCm 7.14 Python SDK images only provide the versioned soname, while TVM-FFI
    still links with ``-lamdhip64``. Supply a cache-local unversioned symlink via
    an explicit linker search path without modifying the Python environment.
    """
    candidates: list[pathlib.Path] = []
    if os.getenv("ROCM_HOME"):
        candidates.append(pathlib.Path(os.environ["ROCM_HOME"]))
    try:
        from torch.utils.cpp_extension import ROCM_HOME

        if ROCM_HOME:
            candidates.append(pathlib.Path(ROCM_HOME))
    except ImportError:
        pass
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec and spec.submodule_search_locations:
        candidates.append(pathlib.Path(next(iter(spec.submodule_search_locations))))
    candidates.append(pathlib.Path("/opt/rocm"))

    for rocm_home in dict.fromkeys(candidates):
        library_dir = rocm_home / "lib"
        unversioned = library_dir / "libamdhip64.so"
        link_dir = library_dir
        if not unversioned.exists():
            versioned = sorted(library_dir.glob("libamdhip64.so.*"))
            if not versioned:
                continue
            link_dir = pathlib.Path.home() / ".cache" / "freetoken" / "rocm-lib"
            link_dir.mkdir(parents=True, exist_ok=True)
            compat_link = link_dir / "libamdhip64.so"
            if not compat_link.exists() and not compat_link.is_symlink():
                try:
                    compat_link.symlink_to(versioned[-1])
                except FileExistsError:
                    # Multiple tensor-parallel ranks may prepare the same cache.
                    pass

        return [f"-L{link_dir}", f"-Wl,-rpath,{library_dir}"]

    raise RuntimeError("Unable to locate libamdhip64 for ROCm JIT linking")


CPP_TEMPLATE_TYPE: TypeAlias = Union[int, float, bool]


class CppArgList(list[str]):
    def __str__(self) -> str:
        return ", ".join(self)


class KernelConfig(NamedTuple):
    num_threads: int
    max_occupancy: int
    use_pdl: bool

    @property
    def template_args(self) -> str:
        pdl = "true" if self.use_pdl else "false"
        return f"{self.num_threads},{self.max_occupancy},{pdl}"


def _make_name(*args: str) -> str:
    return "freetoken__" + "_".join(str(arg) for arg in args)


def _env_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def _freetoken_version() -> str:
    from freetoken.version import __version__

    return __version__


def _version_parts(version: str) -> Tuple[str, List[str]]:
    """Split a PEP 440 version string into (release, local segments):
    "0.1.1+cu130.g3f01615" -> ("0.1.1", ["cu130", "g3f01615"])."""
    base, _, local = version.partition("+")
    return base, local.split(".") if local else []


def _build_stamps(segments: List[str]) -> set[str]:
    """The `g<sha>` commit-stamp tokens of a local version segment list
    (stamped by scripts/build-release-wheels.sh)."""
    return {s for s in segments if re.fullmatch(r"g[0-9a-f]{7,40}", s)}


def _kernel_cache_version_ok(cache_version: str, runtime_version: str) -> bool:
    """Same release -- and, when both sides carry a `g<sha>` stamp, the same build.

    The cache wheel extends the runtime's version with local segments (`+cu130`,
    `.g<sha>`), so the old string-prefix test cannot pair a stamped runtime with its
    cache; and comparing the stamps rejects a runtime/cache pair from two different
    builds, which bare release numbers (both `0.1.1`) could never detect. Either side
    may lack a stamp (dev builds) -- then only the release part is compared."""
    cache_base, cache_local = _version_parts(cache_version)
    runtime_base, runtime_local = _version_parts(runtime_version)
    if cache_base != runtime_base:
        return False
    cache_stamps = _build_stamps(cache_local)
    runtime_stamps = _build_stamps(runtime_local)
    return not (cache_stamps and runtime_stamps and cache_stamps != runtime_stamps)


def _parse_arch_tuple(raw: str) -> Tuple[int, int] | None:
    parts = str(raw).strip().rstrip("a").split(".")
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def _arch_supported_by_cache(arches: List[str] | Tuple[str, ...] | None, device_cc: Tuple[int, int] | None = None) -> bool:
    """True when ``device_cc`` has a SASS cubin in ``arches`` or can forward-JIT the highest PTX."""
    if not arches:
        return True
    parsed = [t for t in (_parse_arch_tuple(a) for a in arches) if t is not None]
    if not parsed:
        return True
    if device_cc is None:
        try:
            import torch

            if not torch.cuda.is_available():
                return True
            maj, min_ = torch.cuda.get_device_capability()
            device_cc = (int(maj), int(min_))
        except Exception:
            return True
    return device_cc in parsed or device_cc >= max(parsed)


_AUTO_FETCH_ATTEMPTED: set[Tuple[str, int]] = set()


def _validate_cache_meta(cache_dir: pathlib.Path, runtime_version: str, torch_major: int | None) -> bool:
    from freetoken.kernel.cache_fetch import read_cache_meta

    meta = read_cache_meta(cache_dir)
    if meta is None:
        return False
    cache_ver = str(meta.get("full_version") or meta.get("version") or "0.0.0+unknown")
    if not _env_enabled(DISABLE_KERNEL_CACHE_VERSION_CHECK_ENV):
        if not _kernel_cache_version_ok(cache_ver, runtime_version):
            return False
        cache_cuda = meta.get("cuda_major")
        if torch_major is not None and cache_cuda is not None and int(cache_cuda) != torch_major:
            return False
    arches = meta.get("arches")
    if isinstance(arches, (list, tuple)) and not _arch_supported_by_cache(arches):
        return False
    return True


def _try_installed_kernel_package(pkg_name: str, runtime_version: str, *, strict_mismatch: bool) -> pathlib.Path | None:
    try:
        package = importlib.import_module(pkg_name)
    except ModuleNotFoundError as exc:
        if exc.name == pkg_name:
            return None
        raise

    package_version = str(getattr(package, "__version__", "0.0.0+unknown"))
    if not _env_enabled(DISABLE_KERNEL_CACHE_VERSION_CHECK_ENV):
        if not _kernel_cache_version_ok(package_version, runtime_version):
            if strict_mismatch:
                raise RuntimeError(
                    f"{pkg_name} version {package_version!r} does not match ruskinfer version {runtime_version!r}"
                )
            return None
        cache_cuda = re.search(r"\+cu(\d{2,})", package_version)
        if cache_cuda is not None:
            from freetoken.kernel._toolchain import torch_cuda_major

            cache_major = int(cache_cuda.group(1)[:-1])
            torch_major = torch_cuda_major()
            if torch_major is not None and cache_major != torch_major:
                if strict_mismatch:
                    raise RuntimeError(
                        f"{pkg_name} {package_version!r} was built for CUDA "
                        f"{cache_major}.x but torch runs CUDA {torch_major}.x -- install "
                        "the kernel-cache wheel matching this torch build"
                    )
                return None

    get_jit_cache_dir = getattr(package, "get_jit_cache_dir", None)
    if get_jit_cache_dir is None:
        raise RuntimeError(f"{pkg_name} does not expose get_jit_cache_dir()")
    cache_dir = pathlib.Path(get_jit_cache_dir()).expanduser()

    arches = getattr(package, "SUPPORTED_ARCHES", None)
    if arches is None:
        from freetoken.kernel.cache_fetch import read_cache_meta

        meta = read_cache_meta(cache_dir)
        if meta is not None and isinstance(meta.get("arches"), list):
            arches = meta["arches"]
    if arches and not _arch_supported_by_cache(arches):
        return None
    return cache_dir


def _kernel_cache_dir() -> pathlib.Path | None:
    if _env_enabled(DISABLE_KERNEL_CACHE_ENV):
        return None

    override = os.getenv(KERNEL_CACHE_DIR_ENV)
    if override:
        return pathlib.Path(override).expanduser()

    runtime_version = _freetoken_version()

    # 1. Installed wheel packages: check optional `ruskinfer_kernels_cu{major}` first,
    # then legacy `freetoken_kernel_cache`.
    from freetoken.kernel._toolchain import torch_cuda_major

    torch_major: int | None = None
    is_rocm = False
    try:
        is_rocm = _is_rocm()
        if not is_rocm:
            torch_major = torch_cuda_major()
    except Exception:
        pass

    if torch_major is not None:
        opt_pkg = f"ruskinfer_kernels_cu{torch_major}"
        found = _try_installed_kernel_package(opt_pkg, runtime_version, strict_mismatch=False)
        if found is not None:
            return found

    found = _try_installed_kernel_package(KERNEL_CACHE_PACKAGE, runtime_version, strict_mismatch=True)
    if found is not None:
        return found

    # 2. Downloaded kernel-cache bundle under ~/.cache/ruskinfer/kernels/v<ver>-cu<major>/
    if is_rocm or torch_major is None:
        return None

    from freetoken.kernel import cache_fetch

    base_ver = cache_fetch.base_version_of(runtime_version)
    cached = cache_fetch.local_cache_dir(base_ver, torch_major)
    if cached.is_dir() and any(cached.glob("freetoken__*")):
        if _validate_cache_meta(cached, runtime_version, torch_major):
            return cached

    # 3. Implicit one-shot auto-fetch from GitHub Releases (no-op when offline or disabled).
    key = (base_ver, torch_major)
    if cache_fetch.auto_fetch_enabled() and key not in _AUTO_FETCH_ATTEMPTED:
        _AUTO_FETCH_ATTEMPTED.add(key)
        fetched = cache_fetch.fetch_kernel_cache(
            cuda_major=torch_major,
            version=runtime_version,
            strict=False,
        )
        if fetched is not None and _validate_cache_meta(fetched, runtime_version, torch_major):
            return fetched

    return None


def _load_prebuilt(name: str) -> Module | None:
    cache_dir = _kernel_cache_dir()
    if cache_dir is None:
        if _env_enabled(DISABLE_JIT_ENV):
            raise RuntimeError(
                "JIT compilation is disabled by FREETOKEN_DISABLE_JIT, "
                f"but no prebuilt kernel cache is configured for {name!r}"
            )
        return None

    so_path = cache_dir / name / f"{name}.so"
    if so_path.exists():
        import tvm_ffi

        return tvm_ffi.load_module(str(so_path))

    if _env_enabled(DISABLE_JIT_ENV):
        raise RuntimeError(
            "JIT compilation is disabled by FREETOKEN_DISABLE_JIT, "
            f"but prebuilt kernel {name!r} was not found at {so_path}"
        )
    return None


def _make_wrapper(tup: Tuple[str, str]) -> str:
    export_name, kernel_name = tup
    return f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({export_name}, ({kernel_name}));"


def make_cpp_args(*args: CPP_TEMPLATE_TYPE) -> CppArgList:
    def _convert(arg: CPP_TEMPLATE_TYPE) -> str:
        if isinstance(arg, bool):
            return "true" if arg else "false"
        if isinstance(arg, (int, float)):
            return str(arg)
        raise TypeError(f"Unsupported argument type for cpp template: {type(arg)}")

    return CppArgList(_convert(arg) for arg in args)


def _tree_digest(root: pathlib.Path, parts: Tuple[str, ...]) -> str:
    import hashlib

    h = hashlib.sha256()
    for f in sorted(f for part in parts for f in (root / part).rglob("*") if f.is_file()):
        data = f.read_bytes()
        h.update(f"{f.relative_to(root).as_posix()}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()[:16]


@cache
def _shared_csrc(parts: Tuple[str, ...]) -> pathlib.Path:
    """A copy of ``csrc/<parts>`` in a folder named after its contents, or ``csrc`` itself when that is not possible.

    tvm-ffi keys its build cache on source *paths*, so each git worktree compiled its own copy of identical kernels
    (3.5 minutes for ggml). Building from a path that depends only on the contents lets checkouts share the result,
    and an edited source gets a new path, hence a new build. Installed packages already have one stable path.
    """
    if _env_enabled(DISABLE_SHARED_SRC_ENV) or not (KERNEL_PATH.parents[3] / "pyproject.toml").is_file():
        return KERNEL_PATH
    import shutil
    import tempfile

    base = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache") / "freetoken" / "kernel-src"
    try:
        digest = _tree_digest(KERNEL_PATH, parts)
        shared = base / digest
        if not shared.is_dir():
            base.mkdir(parents=True, exist_ok=True)
            tmp = pathlib.Path(tempfile.mkdtemp(prefix=".tmp-", dir=base))
            try:
                for part in parts:
                    shutil.copytree(KERNEL_PATH / part, tmp / part, copy_function=shutil.copyfile)
                for f in tmp.rglob("*"):
                    if f.is_file():
                        f.chmod(0o444)
                with contextlib.suppress(OSError):  # another process put the same contents there first
                    tmp.rename(shared)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        # Never compile a copy that someone edited or that changed while it was being made.
        return shared if _tree_digest(shared, parts) == digest else KERNEL_PATH
    except OSError:
        return KERNEL_PATH


def _build_paths(paths: List[str], build_directory: str | None) -> List[str]:
    """``paths`` with those under ``csrc`` moved to its shared copy; an explicit build directory shares nothing."""
    inside = [pathlib.Path(p).is_relative_to(KERNEL_PATH.resolve()) for p in paths]
    if build_directory is not None or not any(inside):
        return paths
    rel = [pathlib.Path(p).relative_to(KERNEL_PATH.resolve()) if i else None for p, i in zip(paths, inside)]
    # ggml is large and rarely changes: keep it out of the other kernels' key, and them out of its key.
    parts = ("ggml", "include") if any(r and r.parts[0] == "ggml" for r in rel) else ("include", "jit", "src")
    root = _shared_csrc(parts).resolve()
    return [p if r is None else str(root / r) for p, r in zip(paths, rel)]


def _cudart_link_flags() -> List[str]:
    from freetoken.kernel._toolchain import cudart_link_flags

    return cudart_link_flags()


def load_aot(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    build_directory: str | None = None,
) -> Module:
    name = _make_name(*args)
    prebuilt = _load_prebuilt(name)
    if prebuilt is not None:
        return prebuilt

    is_rocm = _is_rocm()
    arch_list: List[str] = []
    if cuda_files:
        if is_rocm:
            arch_list = _rocm_arch_list()
        else:
            from freetoken.kernel._toolchain import check_nvcc_matches_torch

            check_nvcc_matches_torch()
            arch_list = _cuda_arch_list()

    from tvm_ffi.cpp import load

    cpp_files = cpp_files or []
    cuda_files = cuda_files or []
    extra_cflags = extra_cflags or []
    extra_cuda_cflags = extra_cuda_cflags or []
    extra_ldflags = extra_ldflags or []
    extra_include_paths = extra_include_paths or []

    cpp_files = [str((KERNEL_PATH / "src" / f).resolve()) for f in cpp_files]
    cuda_files = [str((KERNEL_PATH / "src" / f).resolve()) for f in cuda_files]
    include_paths = [str(pathlib.Path(p).resolve()) for p in DEFAULT_INCLUDE + extra_include_paths]
    paths = _build_paths(cpp_files + cuda_files + include_paths, build_directory)
    n_cpp, n_src = len(cpp_files), len(cpp_files) + len(cuda_files)
    cpp_files, cuda_files, include_paths = paths[:n_cpp], paths[n_cpp:n_src], paths[n_src:]

    if is_rocm:
        cuda_cflags = _hip_cflags(extra_cuda_cflags, arch_list)
        runtime_ldflags = _rocm_link_flags()
        arch_list_env = ROCM_ARCH_LIST_ENV
    else:
        cuda_cflags = _cuda_cflags(extra_cuda_cflags, arch_list)
        runtime_ldflags = _cudart_link_flags()
        arch_list_env = CUDA_ARCH_LIST_ENV

    with _pin_tvm_ffi_arch_ctx(arch_list, arch_list_env):
        return load(
            name,
            cpp_files=cpp_files,
            cuda_files=cuda_files,
            extra_cflags=DEFAULT_CFLAGS + extra_cflags,
            extra_cuda_cflags=cuda_cflags,
            extra_ldflags=DEFAULT_LDFLAGS + runtime_ldflags + extra_ldflags,
            extra_include_paths=include_paths,
            build_directory=build_directory,
        )


def load_jit(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    cpp_wrappers: List[Tuple[str, str]] | None = None,
    cuda_wrappers: List[Tuple[str, str]] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    build_directory: str | None = None,
) -> Module:
    name = _make_name(*args)
    prebuilt = _load_prebuilt(name)
    if prebuilt is not None:
        return prebuilt

    is_rocm = _is_rocm()
    arch_list: List[str] = []
    if cuda_files or cuda_wrappers:
        if is_rocm:
            arch_list = _rocm_arch_list()
        else:
            from freetoken.kernel._toolchain import check_nvcc_matches_torch

            check_nvcc_matches_torch()
            arch_list = _cuda_arch_list()

    from tvm_ffi.cpp import load_inline

    cpp_files = cpp_files or []
    cuda_files = cuda_files or []
    cpp_wrappers = cpp_wrappers or []
    cuda_wrappers = cuda_wrappers or []
    extra_cflags = extra_cflags or []
    extra_cuda_cflags = extra_cuda_cflags or []
    extra_ldflags = extra_ldflags or []
    extra_include_paths = extra_include_paths or []

    # include cpp files
    cpp_paths = [str((KERNEL_PATH / "jit" / f).resolve()) for f in cpp_files]
    cuda_paths = [str((KERNEL_PATH / "jit" / f).resolve()) for f in cuda_files]
    include_paths = [str(pathlib.Path(p).resolve()) for p in DEFAULT_INCLUDE + extra_include_paths]
    paths = _build_paths(cpp_paths + cuda_paths + include_paths, build_directory)
    n_cpp, n_src = len(cpp_paths), len(cpp_paths) + len(cuda_paths)
    cpp_paths, cuda_paths, include_paths = paths[:n_cpp], paths[n_cpp:n_src], paths[n_src:]
    cpp_sources = [f'#include "{path}"' for path in cpp_paths]
    cpp_sources += [_make_wrapper(tup) for tup in cpp_wrappers]

    # include cuda files
    cuda_sources = [f'#include "{path}"' for path in cuda_paths]
    cuda_sources += [_make_wrapper(tup) for tup in cuda_wrappers]

    if is_rocm:
        cuda_cflags = _hip_cflags(extra_cuda_cflags, arch_list)
        runtime_ldflags = _rocm_link_flags()
        arch_list_env = ROCM_ARCH_LIST_ENV
    else:
        cuda_cflags = _cuda_cflags(extra_cuda_cflags, arch_list)
        runtime_ldflags = _cudart_link_flags()
        arch_list_env = CUDA_ARCH_LIST_ENV

    with _pin_tvm_ffi_arch_ctx(arch_list, arch_list_env):
        return load_inline(
            name,
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            extra_cflags=DEFAULT_CFLAGS + extra_cflags,
            extra_cuda_cflags=cuda_cflags,
            extra_ldflags=DEFAULT_LDFLAGS + runtime_ldflags + extra_ldflags,
            extra_include_paths=include_paths,
            build_directory=build_directory,
        )
