from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "williamkgmartin/ruskinfer"
REPO_ENV = "RUSKINFER_KERNEL_CACHE_REPO"
URL_BASE_ENV = "RUSKINFER_KERNEL_CACHE_URL_BASE"
AUTO_FETCH_ENV = "RUSKINFER_AUTO_FETCH_KERNELS"
OFFLINE_ENV = "FREETOKEN_OFFLINE"
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

MANIFEST_NAME = "kernels-manifest.json"
CACHE_META_NAME = "cache_meta.json"


def _env_true(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def _env_false(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _FALSE_VALUES


def auto_fetch_enabled() -> bool:
    """Implicit first-launch download enabled unless disabled or offline."""
    if _env_true(OFFLINE_ENV):
        return False
    raw = os.getenv(AUTO_FETCH_ENV, "").strip().lower()
    if raw in _FALSE_VALUES:
        return False
    return True


def base_version_of(version: str | None = None) -> str:
    if version is None:
        from freetoken.version import __version__

        version = __version__
    base, _, _ = version.partition("+")
    return base.lstrip("v")


def cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    root = Path(xdg) if xdg else (Path.home() / ".cache")
    return root / "ruskinfer" / "kernels"


def local_cache_dir(base_version: str, cuda_major: int) -> Path:
    return cache_root() / f"v{base_version.lstrip('v')}-cu{cuda_major}"


def release_base_url(base_version: str) -> str:
    override = os.environ.get(URL_BASE_ENV, "").strip().rstrip("/")
    if override:
        return override
    repo = os.environ.get(REPO_ENV, DEFAULT_REPO).strip() or DEFAULT_REPO
    return f"https://github.com/{repo}/releases/download/v{base_version.lstrip('v')}"


def read_cache_meta(cache_dir: Path) -> dict[str, Any] | None:
    meta_path = cache_dir / CACHE_META_NAME
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_cuda_major() -> int | None:
    try:
        from freetoken.kernel._toolchain import torch_cuda_major

        return torch_cuda_major()
    except Exception:
        return None


def _download_to(url: str, dest: Path, *, timeout: float = 30.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "ruskinfer-cache-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        with dest.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    root_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                raise ValueError(f"Unsafe archive member path: {member.name!r}")
            target = (dest_dir / member.name).resolve()
            if target != root_resolved and root_resolved not in target.parents:
                raise ValueError(f"Archive member escapes target directory: {member.name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink in kernel bundle: {member.name!r}")
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def _resolve_extracted_root(staging: Path) -> Path:
    if (staging / CACHE_META_NAME).is_file() or any(staging.glob("freetoken__*")):
        return staging
    children = [p for p in staging.iterdir() if p.is_dir()]
    if len(children) == 1:
        sub = children[0]
        if (sub / CACHE_META_NAME).is_file() or any(sub.glob("freetoken__*")):
            return sub
    return staging


def _validate_manifest_entry(manifest: dict[str, Any], cuda_major: int) -> dict[str, Any]:
    bundles = manifest.get("bundles")
    if not isinstance(bundles, dict):
        raise ValueError("Invalid kernels manifest: missing 'bundles' mapping")
    key = f"cu{cuda_major}"
    entry = bundles.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"No prebuilt kernel bundle for {key!r} in manifest")
    for field in ("filename", "sha256"):
        if not isinstance(entry.get(field), str) or not entry[field]:
            raise ValueError(f"Invalid kernels manifest entry for {key!r}: missing {field!r}")
    return entry


def fetch_kernel_cache(
    cuda_major: int | None = None,
    version: str | None = None,
    *,
    force: bool = False,
    quiet: bool = False,
    strict: bool = True,
) -> Path | None:
    """Download and verify a prebuilt kernel-cache bundle into `~/.cache/ruskinfer/kernels/`.

    When ``strict=False`` (implicit auto-fetch), network/HTTP/missing-release errors log a
    concise notice and return ``None`` so callers can fall back to ``nvcc`` JIT cleanly.
    """
    base_ver = base_version_of(version)
    major = cuda_major if cuda_major is not None else _detect_cuda_major()
    if major is None:
        if strict:
            raise RuntimeError("Could not determine PyTorch CUDA major version; pass --cuda 12 or --cuda 13")
        return None

    target_dir = local_cache_dir(base_ver, major)
    if not force and read_cache_meta(target_dir) is not None and any(target_dir.glob("freetoken__*")):
        return target_dir

    if _env_true(OFFLINE_ENV):
        if strict:
            raise RuntimeError(f"Kernel cache fetch disabled because {OFFLINE_ENV}=1")
        return None

    base_url = release_base_url(base_ver)
    manifest_url = f"{base_url}/{MANIFEST_NAME}"
    cache_root().mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=str(cache_root())) as tmp_str:
        tmp_dir = Path(tmp_str)
        manifest_path = tmp_dir / MANIFEST_NAME
        try:
            _download_to(manifest_url, manifest_path, timeout=15.0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = _validate_manifest_entry(manifest, major)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            if strict:
                raise RuntimeError(f"Failed to fetch kernel manifest from {manifest_url}: {exc}") from exc
            if not quiet:
                print(
                    f"[ruskinfer] Prebuilt cu{major} kernel bundle unavailable for v{base_ver} ({exc}); falling back to local JIT.",
                    file=sys.stderr,
                    flush=True,
                )
            return None

        filename = entry["filename"]
        if "/" in filename or "\\" in filename or ".." in filename:
            msg = f"Unsafe bundle filename in manifest: {filename!r}"
            if strict:
                raise ValueError(msg)
            return None

        expected_sha = entry["sha256"].strip().lower()
        bundle_url = entry.get("url") or f"{base_url}/{filename}"
        archive_path = tmp_dir / filename
        if not quiet:
            size_mb = entry.get("size_bytes")
            size_note = f" ({size_mb / (1 << 20):.1f} MiB)" if isinstance(size_mb, (int, float)) and size_mb > 0 else ""
            print(f"[ruskinfer] Downloading prebuilt cu{major} kernels for v{base_ver}{size_note}...", file=sys.stderr, flush=True)

        try:
            _download_to(bundle_url, archive_path, timeout=300.0)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if strict:
                raise RuntimeError(f"Failed to download kernel bundle from {bundle_url}: {exc}") from exc
            if not quiet:
                print(
                    f"[ruskinfer] Kernel bundle download failed ({exc}); falling back to local JIT.",
                    file=sys.stderr,
                    flush=True,
                )
            return None

        actual_sha = _sha256_file(archive_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )

        staging = tmp_dir / "extracted"
        staging.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(archive_path, staging)
        src_root = _resolve_extracted_root(staging)

        meta_path = src_root / CACHE_META_NAME
        if not meta_path.is_file():
            meta = {
                "schema": 1,
                "version": base_ver,
                "full_version": str(manifest.get("full_version") or base_ver),
                "cuda_major": major,
                "arches": list(entry.get("arches") or []),
            }
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        # Atomic swap into target_dir (best effort backup if replacing an existing cache).
        backup_dir: Path | None = None
        if target_dir.exists():
            backup_dir = tmp_dir / "old"
            target_dir.replace(backup_dir)
        try:
            src_root.replace(target_dir)
        except OSError:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                backup_dir.replace(target_dir)
            raise

    if not quiet:
        print(f"[ruskinfer] Cached prebuilt cu{major} kernels at {target_dir}", file=sys.stderr, flush=True)
    return target_dir


def cache_status(cuda_major: int | None = None, version: str | None = None) -> dict[str, Any]:
    base_ver = base_version_of(version)
    major = cuda_major if cuda_major is not None else _detect_cuda_major()
    root = cache_root()
    entries: list[dict[str, Any]] = []
    if root.is_dir():
        for p in sorted(root.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            meta = read_cache_meta(p)
            num_so = len(list(p.glob("freetoken__*/*.so")))
            entries.append({"path": str(p), "meta": meta, "num_kernels": num_so})

    active_dir = local_cache_dir(base_ver, major) if major is not None else None
    active_meta = read_cache_meta(active_dir) if active_dir is not None else None
    return {
        "version": base_ver,
        "cuda_major": major,
        "cache_root": str(root),
        "auto_fetch_enabled": auto_fetch_enabled(),
        "active_cache_dir": str(active_dir) if active_dir is not None else None,
        "active_cache_present": active_meta is not None and active_dir is not None and any(active_dir.glob("freetoken__*")),
        "active_cache_meta": active_meta,
        "entries": entries,
    }


def clear_kernel_cache() -> list[Path]:
    removed: list[Path] = []
    root = cache_root()
    if not root.is_dir():
        return removed
    for p in sorted(root.iterdir()):
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(p)
        elif p.is_file():
            p.unlink()
            removed.append(p)
    return removed


def main(argv: list[str] | None = None, *, prog: str = "ruskinfer cache") -> int:
    import argparse

    ap = argparse.ArgumentParser(prog=prog, description="Inspect, fetch, or clear prebuilt RuskInfer CUDA kernel caches.")
    sub = ap.add_subparsers(dest="action")

    p_status = sub.add_parser("status", help="Show local kernel cache status")
    p_status.add_argument("--json", action="store_true", help="Print JSON output")

    p_fetch = sub.add_parser("fetch", help="Download and verify prebuilt CUDA kernels for this version")
    p_fetch.add_argument("--cuda", type=int, choices=[12, 13], default=None, help="CUDA major version (default: auto-detect from PyTorch)")
    p_fetch.add_argument("--version", default=None, help="RuskInfer version (default: installed version)")
    p_fetch.add_argument("--force", action="store_true", help="Re-download even if already cached")
    p_fetch.add_argument("--quiet", action="store_true", help="Suppress progress messages")

    sub.add_parser("clear", help="Remove all downloaded kernel caches")

    ns = ap.parse_args(argv)
    action = ns.action or "status"
    if action == "status":
        st = cache_status()
        if getattr(ns, "json", False):
            print(json.dumps(st, indent=2))
        else:
            print(f"Cache root   : {st['cache_root']}")
            print(f"Auto-fetch   : {'enabled' if st['auto_fetch_enabled'] else 'disabled'}")
            cuda_str = f"cu{st['cuda_major']}" if st["cuda_major"] is not None else "unknown"
            print(f"Active target: v{st['version']} ({cuda_str}) -> {'present' if st['active_cache_present'] else 'not downloaded'}")
            if st["active_cache_present"] and st["active_cache_meta"]:
                arches = st["active_cache_meta"].get("arches") or []
                print(f"Active arches: {', '.join(str(a) for a in arches) or 'unspecified'}")
            for entry in st["entries"]:
                print(f"  - {entry['path']} ({entry['num_kernels']} kernels)")
        return 0
    if action == "fetch":
        try:
            path = fetch_kernel_cache(
                cuda_major=ns.cuda,
                version=ns.version,
                force=ns.force,
                quiet=ns.quiet,
                strict=True,
            )
            if path is None:
                return 1
            return 0
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if action == "clear":
        removed = clear_kernel_cache()
        if removed:
            print(f"Removed {len(removed)} cache entr{'y' if len(removed) == 1 else 'ies'} from {cache_root()}.")
        else:
            print(f"Kernel cache is already empty ({cache_root()}).")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
