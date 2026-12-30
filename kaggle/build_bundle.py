#!/usr/bin/env python3
"""Pack this checkout for a Kaggle GPU T4 x2 session: ruskinfer-multigpu.zip (upload as a private dataset) and the notebook.

The released wheel supplies the compiled extensions and the zip replaces its Python files. The one extension this branch changes,
_row_store, is compiled in the session (build_row_store.py).
"""
import json, subprocess, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
files = subprocess.run(["git", "ls-files", "python/freetoken/*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
files = sorted({*files, "scripts/bench_multi_gpu.py", "kaggle/build_row_store.py", "python/freetoken/kernel/csrc/row_store/row_store_ext.cpp"})
with zipfile.ZipFile(HERE / "ruskinfer-multigpu.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(ROOT / f, f)

CELLS = [
    ("markdown", """# ruskinfer on two T4s
1. Settings: Accelerator **GPU T4 x2**, Internet **on**.
2. Add Input: the private dataset holding `ruskinfer-multigpu.zip`.
3. Run all. Results land in `/kaggle/working/*.json` with the server logs next to them."""),
    ("code", """!nvidia-smi; nvidia-smi topo -m; nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max --format=csv; free -g; nproc; df -h /kaggle/working /kaggle/temp /tmp /dev/shm 2>/dev/null; uname -r"""),
    ("code", """# A clean environment; the wheel brings the compiled parts, the zip this branch's Python files and _row_store source
import re, subprocess, os, glob
smi = subprocess.run("nvidia-smi", capture_output=True, text=True).stdout
cuda = int(re.search(r"CUDA Version: (\\d+)", smi).group(1))
W = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
os.environ["W"], os.environ["CU"] = W, str(cuda)
!pip install -q uv && uv venv -q --python 3.12 $W/venv
if cuda < 13:
    !uv pip install -q --python $W/venv/bin/python --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" "torchvision>=0.29,<0.30"
!uv pip install -q --python $W/venv/bin/python "ruskinfer==0.2.0" ninja huggingface_hub
found = glob.glob("/kaggle/input/**/ruskinfer-multigpu.zip", recursive=True)
if found:
    !mkdir -p $W/src && unzip -qo {found[0]} -d $W/src
else:  # Kaggle unpacks uploaded zips
    src = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/scripts/bench_multi_gpu.py", recursive=True)[0]))
    !cp -r {src} $W/src
!cp -r $W/src/python/freetoken/. $($W/venv/bin/python -c "import importlib.util as u; print(u.find_spec('freetoken').submodule_search_locations[0])")/
!$W/venv/bin/python $W/src/kaggle/build_row_store.py
!$W/venv/bin/python -m freetoken.ruskin_serve --version; $W/venv/bin/ruskinfer cache fetch; $W/venv/bin/ruskinfer doctor"""),
    ("code", """# About 32 GB; stops early if the disk cannot hold it
import shutil
assert shutil.disk_usage(W).free > 34e9, f"only {shutil.disk_usage(W).free/1e9:.0f} GB free in {W}"
!$W/venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir $W/model
MODEL = sorted(glob.glob(f"{W}/model/**/*UD-IQ4_XS*00001-of*.gguf", recursive=True) or glob.glob(f"{W}/model/**/*UD-IQ4_XS*.gguf", recursive=True))[0]
os.environ["MODEL"] = MODEL; print(MODEL)"""),
    ("code", """# The main question first: is split experts faster than one GPU, and than split layers?
!$W/venv/bin/python $W/src/scripts/bench_multi_gpu.py $MODEL --only one,ep,pp --out /kaggle/working/t4.json"""),
    ("code", """# Where the exchange spends its time, speculation, and CPU help
!$W/venv/bin/python $W/src/scripts/bench_multi_gpu.py $MODEL --only ep-timing,one-mtp,ep-mtp,ep-hybrid --out /kaggle/working/t4_more.json"""),
    ("code", """# The same two cards held to the memory of an RTX 2070 Super
!$W/venv/bin/python $W/src/scripts/bench_multi_gpu.py $MODEL --only one,ep,pp,ep-hybrid --vram-gb 8 --out /kaggle/working/t4_as_8gb.json"""),
    ("code", """!cd /kaggle/working && zip -qr results.zip *.json *.logs && ls -la results.zip"""),
]
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "accelerator": "GPU"}, "cells": []}
for i, (kind, src) in enumerate(CELLS):
    cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    nb["cells"].append(cell)
(HERE / "multi_gpu_t4x2.ipynb").write_text(json.dumps(nb, indent=1))
print(f"{len(files)} files, {(HERE / 'ruskinfer-multigpu.zip').stat().st_size >> 10} KiB")
