#!/usr/bin/env python3
"""Reproduce (and then verify the fix for) the failure that killed two runs: the REAL lab_proxy.py is polled for /lab/admin/status BEFORE
lab_admin.py exists (the worker is still extracting the bundle). Python caches that failed import lookup, so the same running proxy kept answering
HTTP 503 'No module named lab_admin' after the file appeared.

    python3 ops/test_proxy_import.py [--proxy terraform/qwen4-moe/lab/lab_proxy.py] [--strip-fix]   (--strip-fix = the OLD behaviour, to reproduce)

One proxy process is started and NEVER restarted. Steps: poll (expect 503) -> create the module file -> poll again (expect 200 after the fix).
The proxy's hard-coded /opt/lab paths are rebased into a sandbox; nothing else is changed.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 18083


def call(method, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default=str(ROOT / "terraform/qwen4-moe/lab/lab_proxy.py"))
    ap.add_argument("--strip-fix", action="store_true")
    ap.add_argument("--sandbox", default="/tmp/proxy_import_sandbox")
    a = ap.parse_args()
    box = Path(a.sandbox)
    shutil.rmtree(box, ignore_errors=True)
    (box / "trace").mkdir(parents=True)
    (box / "bin").mkdir()
    ops = box / "plugin_ops"                                   # NOT created yet: this is the worker before the bundle is extracted
    (box / "lab_ui.html").write_text("<html></html>")
    (box / "bin/nvidia-smi").write_text('#!/bin/sh\necho "100, 46068, 0, 70"\n')
    (box / "bin/systemd-run").write_text(f'#!/bin/sh\necho "$@" >> {box}/systemd_run.log\n')      # records the poweroff it would schedule
    for f in ("nvidia-smi", "systemd-run"):
        os.chmod(box / "bin" / f, 0o755)
    src = Path(a.proxy).read_text()
    src = src.replace("/opt/lab/plugin/ops", str(ops)).replace("/opt/lab/trace", str(box / "trace")).replace("/opt/lab/lab_ui.html", str(box / "lab_ui.html"))
    src = src.replace("ThreadingHTTPServer((bind, 8080), H)", f"ThreadingHTTPServer((bind, {PORT}), H)")
    if a.strip_fix:
        src = "\n".join(l for l in src.splitlines() if "invalidate_caches" not in l)
    (box / "proxy.py").write_text(src)
    env = {**os.environ, "PATH": f"{box}/bin:{os.environ['PATH']}", "LAB_ADMIN": "1", "LAB_PROXY_BIND": "127.0.0.1"}
    p = subprocess.Popen([sys.executable, str(box / "proxy.py")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = []

    def check(name, ok, detail=""):
        res.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}   [{detail}]")
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2)
            except urllib.error.HTTPError:
                break
            except OSError:
                time.sleep(0.25)
        pid = p.pid
        print(f"proxy pid {pid}, fix {'REMOVED (old behaviour)' if a.strip_fix else 'present'}")
        c1, b1 = call("GET", "/lab/admin/status")
        check("1. before lab_admin.py exists: HTTP 503 'lab_admin not available'", c1 == 503 and "lab_admin" in str(b1), f"{c1} {str(b1)[:70]}")
        c1b, _ = call("GET", "/lab/admin/status")
        check("   a second poll while still missing: still 503 (as the driver polls every 10 s)", c1b == 503, str(c1b))
        # the bundle gets extracted: lab_admin.py appears. The proxy process is NOT restarted.
        ops.mkdir()
        (ops / "lab_admin.py").write_text((ROOT / "ops/lab_admin.py").read_text())
        check("2. proxy process is the same one (no restart)", p.poll() is None and p.pid == pid, f"pid {p.pid}")
        c2, b2 = call("GET", "/lab/admin/status")
        check("3. after extraction, SAME proxy answers HTTP 200 with its status (no restart)", c2 == 200 and "container" in b2, f"{c2} {str(b2)[:90]}")
        c3, b3 = call("POST", "/lab/admin/restart", {"mode": "cached; id"})
        check("4. admin route works after recovery: input validation answers 400, not 503", c3 == 400, f"{c3} {str(b3)[:70]}")
        c4, b4 = call("POST", "/lab/admin/shutdown", {"delay_s": 5})
        check("5. shutdown route still works", c4 == 200, f"{c4}")
    finally:
        p.terminate()
    print(f"{sum(res)}/{len(res)} checks passed")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main())
