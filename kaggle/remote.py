#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["websocket-client"]
# ///
"""Run code on a live Kaggle session through its Jupyter server.

The server URL (Run > Kaggle Jupyter Server > VS Code Compatible URL) is a secret: it is read from
~/.kaggle/jupyter_url and never printed. Code runs in a kernel of our own, reused between calls.

  remote.py 'print(1)'      run code (- reads stdin); a leading ! or % works as in a notebook
  remote.py --timeout 3600 ...   seconds to wait; on expiry the code keeps running remotely
  remote.py --sync          copy this checkout's Python files over the ones installed by the notebook
  remote.py --interrupt | --stop   interrupt or shut down our kernel (not the Kaggle session)
"""
import argparse, base64, io, json, subprocess, sys, tarfile, time, urllib.error, urllib.parse as up, urllib.request, uuid
from pathlib import Path

import websocket

CONF = Path.home() / ".kaggle"
STATE = CONF / "remote_kernel_id"  # --kernel NAME adds a suffix
URL = up.urlsplit((CONF / "jupyter_url").read_text().strip())
if URL.scheme != "https" or not (URL.hostname or "").endswith(".jupyter-proxy.kaggle.net"):
    sys.exit("~/.kaggle/jupyter_url is not a Kaggle Jupyter server URL")


def url(path, scheme="https", **query):
    q = "&".join(x for x in (URL.query, up.urlencode(query)) if x)
    return up.urlunsplit((scheme, URL.netloc, f"{URL.path.rstrip('/')}/{path}", q, ""))


def api(path, method="GET", body=None):
    req = urllib.request.Request(url(path), method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path.split('/')[1]}: HTTP {e.code} (session ended, or the URL is stale?)")
    return json.loads(data) if data else None


def kernel(create=True):
    old = STATE.read_text().strip() if STATE.exists() else None
    if old and any(k["id"] == old for k in api("api/kernels")):
        return old
    if not create:
        sys.exit("no kernel of ours is running")
    new = api("api/kernels", "POST", {"name": "python3"})["id"]
    STATE.write_text(new)
    return new


def run(code, timeout):
    kid, session, mid = kernel(), uuid.uuid4().hex, uuid.uuid4().hex
    try:
        ws = websocket.create_connection(url(f"api/kernels/{kid}/channels", "wss", session_id=session), timeout=60)
    except websocket.WebSocketBadStatusException as e:
        sys.exit(f"kernel channel refused: HTTP {e.status_code}")
    header = {"msg_id": mid, "username": "remote", "session": session, "msg_type": "execute_request", "version": "5.3"}
    content = {"code": code, "silent": False, "store_history": True, "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}
    ws.send(json.dumps({"header": header, "parent_header": {}, "metadata": {}, "content": content, "channel": "shell", "buffers": []}))
    end, failed = time.monotonic() + timeout, False
    while True:
        left = end - time.monotonic()
        if left <= 0:
            print(f"\n[no result after {timeout}s; still running remotely]", file=sys.stderr)
            return 124
        ws.settimeout(min(left, 20))
        try:
            m = json.loads(ws.recv())
        except websocket.WebSocketTimeoutException:
            ws.ping()
            continue
        if m.get("parent_header", {}).get("msg_id") != mid:
            continue
        kind, c = m["msg_type"], m["content"]
        if kind == "stream":
            print(c["text"], end="", flush=True, file=sys.stderr if c["name"] == "stderr" else sys.stdout)
        elif kind in ("execute_result", "display_data"):
            print(c["data"].get("text/plain", ""), flush=True)
        elif kind == "error":
            failed = True
            print("\n".join(c["traceback"]), file=sys.stderr)
        elif kind == "status" and c["execution_state"] == "idle":
            ws.close()
            return int(failed)


def sync_code():
    root = Path(__file__).resolve().parent.parent
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "python/freetoken/*.py", "scripts/*.py", "tests/*.py", "python/freetoken/kernel/csrc/**"], cwd=root, capture_output=True, text=True, check=True).stdout.split()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for n in names:
            t.add(root / n, n)
    return f"""import base64, io, tarfile, shutil, subprocess
_src = "/tmp/src"
tarfile.open(fileobj=io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))).extractall(_src, filter="data")
_site = subprocess.run(["/tmp/venv/bin/python", "-c", "import importlib.util as u; print(u.find_spec('freetoken').submodule_search_locations[0])"], capture_output=True, text=True, check=True).stdout.strip()
shutil.copytree(_src + "/python/freetoken", _site, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.so"))
print("synced {len(names)} files")"""


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("code", nargs="?")
ap.add_argument("--timeout", type=float, default=600)
ap.add_argument("--interrupt", action="store_true")
ap.add_argument("--stop", action="store_true")
ap.add_argument("--sync", action="store_true")
ap.add_argument("--kernel", default="", help="use a second kernel of this name, e.g. to look around while the first is busy")
a = ap.parse_args()
if a.kernel:
    STATE = STATE.with_name(f"{STATE.name}_{a.kernel}")
if a.interrupt:
    api(f"api/kernels/{kernel(False)}/interrupt", "POST")
elif a.stop:
    api(f"api/kernels/{kernel(False)}", "DELETE")
    STATE.unlink()
elif a.sync:
    sys.exit(run(sync_code(), a.timeout))
elif a.code:
    sys.exit(run(sys.stdin.read() if a.code == "-" else a.code, a.timeout))
else:
    ap.error("nothing to run")
