#!/usr/bin/env python3
"""Compile this checkout's row_store_ext.cpp into an installed ruskinfer, whose wheel may hold an older build: build_row_store.py [output dir]."""
import importlib.util
import subprocess
import sys
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths

source = Path(__file__).resolve().parent.parent / "python/freetoken/kernel/csrc/row_store/row_store_ext.cpp"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(importlib.util.find_spec("freetoken").submodule_search_locations[0]) / "kernel"
target = out / f"_row_store{sysconfig.get_config_var('EXT_SUFFIX')}"
subprocess.run(
    ["g++", "-O3", "-std=c++20", "-shared", "-fPIC", "-DTORCH_EXTENSION_NAME=_row_store", f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
     *(f"-I{p}" for p in [*include_paths(), sysconfig.get_path("include")]), str(source), "-o", str(target),
     *(f"-L{p}" for p in library_paths()), "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10"],
    check=True,
)
print(f"built {target}")
