#!/usr/bin/env python3
"""Package prebuilt RuskInfer kernel-cache wheels into GitHub Release tarballs + manifest.

Usage:
  scripts/ci/package-kernel-bundle.py pack --wheel dist/freetoken_kernel_cache-0.1.0+cu130-py3-none-linux_x86_64.whl --out-dir dist/bundles
  scripts/ci/package-kernel-bundle.py pack --jit-cache-dir /path/to/jit_cache --version 0.1.0 --cuda-major 13 --out-dir dist/bundles
  scripts/ci/package-kernel-bundle.py merge-manifest --inputs dist/bundles/meta-cu13.json dist/bundles/meta-cu12.json --out dist/bundles/kernels-manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_version_from_wheel_name(wheel_path: Path) -> tuple[str, int | None, str | None]:
    # freetoken_kernel_cache-0.1.0+cu130.g123456789-py3-none-linux_x86_64.whl
    m = re.match(r"^freetoken_kernel_cache-([^-]+)-", wheel_path.name)
    if not m:
        raise ValueError(f"Cannot parse version from wheel filename: {wheel_path.name}")
    full_ver = m.group(1)
    base_ver = full_ver.partition("+")[0]
    cu = re.search(r"\+cu(\d{2,})", full_ver)
    cuda_major = int(cu.group(1)[:-1]) if cu else None
    cuda_ver = f"{cu.group(1)[:-1]}.{cu.group(1)[-1]}" if cu else None
    return base_ver, cuda_major, cuda_ver


def _read_arches_from_build_meta(build_meta_path: Path) -> list[str]:
    if not build_meta_path.is_file():
        return []
    text = build_meta_path.read_text(encoding="utf-8")
    m = re.search(r"SUPPORTED_ARCHES\s*=\s*\(([^)]*)\)", text)
    if not m:
        return []
    return re.findall(r"['\"]([^'\"]+)['\"]", m.group(1))


def _find_jit_cache_and_meta(extract_dir: Path) -> tuple[Path | None, list[Path]]:
    """Locate `jit_cache/` and candidate `_build_meta.py` paths inside an unpacked wheel.

    Setuptools may place package-data generated during `build_wheel` under
    `<dist>-<ver>.data/purelib/freetoken_kernel_cache/jit_cache/` (valid PEP 427 layout)
    while leaving `_build_meta.py` at top-level `freetoken_kernel_cache/_build_meta.py`.
    """
    candidates = [
        extract_dir / "freetoken_kernel_cache",
        *sorted(extract_dir.glob("*.data/purelib/freetoken_kernel_cache")),
        *sorted(extract_dir.glob("*.data/platlib/freetoken_kernel_cache")),
    ]
    jit_dir: Path | None = None
    meta_candidates: list[Path] = []
    for pkg in candidates:
        if jit_dir is None and (pkg / "jit_cache").is_dir():
            jit_dir = pkg / "jit_cache"
        bm = pkg / "_build_meta.py"
        if bm.is_file():
            meta_candidates.append(bm)
    return jit_dir, meta_candidates


def pack_bundle(
    *,
    out_dir: Path,
    wheel: Path | None = None,
    jit_cache_dir: Path | None = None,
    version: str | None = None,
    cuda_major: int | None = None,
    cuda_version: str | None = None,
    arches: list[str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ruskinfer-kpack-") as tmp_str:
        tmp = Path(tmp_str)
        if wheel is not None:
            if not wheel.is_file():
                raise FileNotFoundError(f"Kernel-cache wheel not found: {wheel}")
            w_base, w_major, w_cver = _parse_version_from_wheel_name(wheel)
            version = version or w_base
            cuda_major = cuda_major if cuda_major is not None else w_major
            cuda_version = cuda_version or w_cver
            extract_dir = tmp / "whl"
            with zipfile.ZipFile(wheel, "r") as zf:
                zf.extractall(extract_dir)
            src_jit, meta_candidates = _find_jit_cache_and_meta(extract_dir)
            if src_jit is None:
                raise FileNotFoundError(f"No jit_cache/ directory inside {wheel}")
            if arches is None:
                meta_file = src_jit / "cache_meta.json"
                if meta_file.is_file():
                    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
                    arches = [str(a) for a in (meta_data.get("arches") or [])]
                else:
                    for bm in meta_candidates:
                        found_arches = _read_arches_from_build_meta(bm)
                        if found_arches:
                            arches = found_arches
                            break
        elif jit_cache_dir is not None:
            src_jit = jit_cache_dir
            if not src_jit.is_dir():
                raise FileNotFoundError(f"jit_cache directory not found: {src_jit}")
            meta_file = src_jit / "cache_meta.json"
            if meta_file.is_file():
                meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
                version = version or str(meta_data.get("version") or "")
                if cuda_major is None and meta_data.get("cuda_major") is not None:
                    cuda_major = int(meta_data["cuda_major"])
                if arches is None and isinstance(meta_data.get("arches"), list):
                    arches = [str(a) for a in meta_data["arches"]]
        else:
            raise ValueError("Provide either --wheel or --jit-cache-dir")

        if not version:
            raise ValueError("Could not determine version; pass --version")
        if cuda_major is None:
            raise ValueError("Could not determine CUDA major; pass --cuda-major")
        version = version.lstrip("v")
        arches = list(arches or [])

        stage_dir = tmp / "bundle"
        shutil.copytree(src_jit, stage_dir)
        meta: dict[str, Any] = {
            "schema": 1,
            "version": version,
            "full_version": f"{version}+cu{cuda_major}0" if not cuda_version else f"{version}+cu{cuda_version.replace('.', '')}",
            "cuda_major": cuda_major,
            "cuda_version": cuda_version or f"{cuda_major}.0",
            "arches": arches,
        }
        (stage_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        tar_name = f"ruskinfer-kernels-v{version}-cu{cuda_major}-linux_x86_64.tar.gz"
        tar_path = out_dir / tar_name
        with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
            for item in sorted(stage_dir.rglob("*")):
                arcname = item.relative_to(stage_dir).as_posix()
                tf.add(item, arcname=arcname, recursive=False)

        digest = _sha256_file(tar_path)
        size_bytes = tar_path.stat().st_size
        entry = {
            "schema": 1,
            "version": version,
            "cuda_major": cuda_major,
            "cuda_version": meta["cuda_version"],
            "arches": arches,
            "filename": tar_name,
            "sha256": digest,
            "size_bytes": size_bytes,
        }
        meta_out = out_dir / f"meta-cu{cuda_major}.json"
        meta_out.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {tar_path} ({size_bytes / (1 << 20):.2f} MiB, sha256={digest[:12]}...)")
        return meta_out


def merge_manifests(inputs: list[Path], out_path: Path) -> Path:
    bundles: dict[str, dict[str, Any]] = {}
    version: str | None = None
    for inp in inputs:
        data = json.loads(inp.read_text(encoding="utf-8"))
        v = str(data["version"]).lstrip("v")
        if version is None:
            version = v
        elif version != v:
            raise ValueError(f"Version mismatch across bundle manifests: {version!r} vs {v!r}")
        key = f"cu{int(data['cuda_major'])}"
        bundles[key] = {
            "filename": data["filename"],
            "sha256": data["sha256"],
            "size_bytes": data["size_bytes"],
            "cuda_major": int(data["cuda_major"]),
            "cuda_version": data.get("cuda_version"),
            "arches": list(data.get("arches") or []),
        }
    manifest = {
        "schema": 1,
        "version": version or "0.0.0",
        "bundles": bundles,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({', '.join(sorted(bundles))})")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a kernel-cache wheel or jit_cache dir into a release tarball + metadata")
    p_pack.add_argument("--wheel", type=Path, default=None)
    p_pack.add_argument("--jit-cache-dir", type=Path, default=None)
    p_pack.add_argument("--version", default=None)
    p_pack.add_argument("--cuda-major", type=int, default=None)
    p_pack.add_argument("--cuda-version", default=None)
    p_pack.add_argument("--arches", default=None, help="Space-separated override (e.g. '7.5 8.0 8.6 8.9 9.0')")
    p_pack.add_argument("--out-dir", type=Path, required=True)

    p_merge = sub.add_parser("merge-manifest", help="Merge per-CUDA meta JSON files into kernels-manifest.json")
    p_merge.add_argument("--inputs", nargs="+", type=Path, required=True)
    p_merge.add_argument("--out", type=Path, required=True)

    ns = ap.parse_args(argv)
    if ns.cmd == "pack":
        arches = ns.arches.split() if ns.arches else None
        pack_bundle(
            out_dir=ns.out_dir,
            wheel=ns.wheel,
            jit_cache_dir=ns.jit_cache_dir,
            version=ns.version,
            cuda_major=ns.cuda_major,
            cuda_version=ns.cuda_version,
            arches=arches,
        )
        return 0
    if ns.cmd == "merge-manifest":
        merge_manifests(ns.inputs, ns.out)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
