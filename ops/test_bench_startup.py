#!/usr/bin/env python3
"""Local reproduction of the benchmark STARTUP path, using the same entry point and config as the EC2 driver.

    python3 ops/test_bench_startup.py --bundle build/lab_bundle.tgz --driver-script <rendered driver.sh> [--scenario all|startup|bootfail|armfail|plan]

What is real:  the driver's own `bench_inner.sh` (extracted from the rendered Terraform template, /opt/lab rebased into a sandbox) ->
               `python3 bench.py --worker .. --bucket .. --run-id .. --deadline-min 215 --export-reserve-min 20 --data ..` from the BUNDLE.
What is fake:  the worker's lab proxy (127.0.0.1:8080: /lab/admin/*, /v1/chat/completions) and shims for `aws`, `docker`, `shutdown`
               (they only log or copy into the sandbox). Nothing here touches AWS or powers anything off.
Scenarios
  plan      bench.py writes a valid plan.json and the deferred sustained stage stays callable and runnable
  startup   worker bootstrap is slow (no boot server -> loading -> ready): bench.py waits, then ADOPTS the resident server (no restart)
  bootfail  the worker never starts its boot server: bench.py fails closed -> diagnostics saved, S3 sync, worker + driver shutdown requested
  armfail   the server is ready but chat requests fail: same fail-closed path, arm.json written with status failed
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8080
RESULTS = []


# ----------------------------------------------------------------------------- fake worker
class Fake:
    def __init__(self, absent_s, loading_s, chat_ok=True, mode="resident-eager", never_boots=False, bundle_missing_s=0.0):
        self.t0 = time.time()
        self.bundle_missing_s = bundle_missing_s
        self.absent_s, self.loading_s, self.chat_ok, self.mode, self.never_boots = absent_s, loading_s, chat_ok, mode, never_boots
        self.calls = []
        self.lock = threading.Lock()

    def phase(self):
        t = time.time() - self.t0
        if self.never_boots or t < self.absent_s:
            return "absent"
        return "loading" if t < self.absent_s + self.loading_s else "ready"

    def status(self):
        ph = self.phase()
        if ph == "absent":
            return {"ts": time.time(), "mode": None, "config": None, "restart_request": None,
                    "container": {"state": "absent", "started_at": None, "exit_code": None}, "healthy": False, "kv_tokens": None, "uptime_s": 600}
        cfg = {"mode": self.mode, "kv": "fixed", "kv_mib": "", "kv_default_bytes": str(10 * 1024 ** 3), "gpu_util": "0.92", "max_seqs": "16",
               "max_len": "8192", "gpu_slots": "64", "host_mib": "192", "layers": "none", "host_policy": "victim", "prefix_caching": "off"}
        started = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.t0 + self.absent_s)) + ".000000000Z"
        return {"ts": time.time(), "mode": self.mode, "config": cfg, "restart_request": None,
                "container": {"state": "running", "started_at": started, "exit_code": 0}, "healthy": ph == "ready",
                "kv_tokens": 294281 if ph == "ready" else None, "uptime_s": 600}


def make_handler(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _record(self, body=None):
            with fake.lock:
                fake.calls.append({"t": round(time.time() - fake.t0, 1), "method": self.command, "path": self.path, "body": body})

        def do_GET(self):
            self._record()
            if self.path == "/lab/admin/status":
                if time.time() - fake.t0 < fake.bundle_missing_s:
                    self._send(503, {"error": "lab_admin not available (bundle not staged?): No module named 'lab_admin'"})
                    return
                self._send(200, fake.status())
            elif self.path == "/lab/metrics":
                self._send(200, {"mode": "resident", "note": "no expert-cache plugin loaded in this mode", "gpu_nvidia_smi": {"memory_used_mib": 34687.0}})
            elif self.path == "/lab/gpu":
                self._send(200, {"memory_used_mib": 34687.0, "memory_total_mib": 46068.0, "util_gpu_pct": 0.0, "power_w": 70.0})
            elif self.path == "/healthz":
                self._send(200 if fake.phase() == "ready" else 503, b"x", "text/plain")
            else:
                self._send(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = {}
            self._record(body if self.path != "/v1/chat/completions" else {"stream": body.get("stream")})
            if self.path == "/v1/chat/completions":
                if not fake.chat_ok:
                    self._send(500, {"error": "simulated inference failure"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok in ("The", " answer", " is", " ok"):
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 4}}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            if self.path in ("/lab/admin/export", "/lab/admin/shutdown", "/lab/admin/restart", "/lab/admin/verify", "/lab/phase", "/lab/control"):
                self._send(200, {"ok": True, "go": True})
            else:
                self._send(404, {})
    return H


# ----------------------------------------------------------------------------- sandbox
def build_sandbox(root, bundle, driver_script):
    root = Path(root)
    shutil.rmtree(root, ignore_errors=True)
    for d in ("opt/lab/bundle", "opt/lab/results", "bin", "fake_s3"):
        (root / d).mkdir(parents=True)
    tarfile.open(bundle).extractall(root / "opt/lab/bundle")
    txt = Path(driver_script).read_text()
    m = re.search(r"cat > /opt/lab/bench_inner\.sh <<'EOS'\n(.*?)\nEOS\n", txt, re.S)
    assert m, "bench_inner.sh not found in the rendered driver script"
    script = m.group(1).replace("/opt/lab", str(root / "opt/lab"))
    script = script.replace("python3 ", f"{sys.executable} ")
    # exactly the driver's command line; only --out is added (bench_run.sh forwards extra flags the same way) so the sandbox is writable
    (root / "bench_inner.sh").write_text(script + "\n")
    os.chmod(root / "bench_inner.sh", 0o755)
    # shims: they log, they never reach AWS, Docker or the machine's power state
    (root / "bin/aws").write_text(f'''#!/usr/bin/env python3
import sys,os,shutil,json,time
S="{root}/fake_s3"; log=open("{root}/aws_calls.log","a"); a=sys.argv[1:]; log.write(json.dumps(a)+"\\n"); log.close()
def loc(u): return os.path.join(S,u.split("s3://",1)[1])
if a[:2]==["s3","sync"]:
    src,dst=a[2],a[3]
    if dst.startswith("s3://"):
        d=loc(dst); os.makedirs(d,exist_ok=True)
        for r,_,fs in os.walk(src):
            for f in fs:
                t=os.path.join(d,os.path.relpath(os.path.join(r,f),src)); os.makedirs(os.path.dirname(t),exist_ok=True); shutil.copy2(os.path.join(r,f),t)
elif a[:2]==["s3","cp"] and a[3]=="-":
    sys.stdout.write(open(loc(a[2])).read())
elif a[:2]==["s3","cp"] and a[3].startswith("s3://"):
    t=loc(a[3]); os.makedirs(os.path.dirname(t),exist_ok=True); shutil.copy2(a[2],t)
elif a[:2]==["s3","ls"]:
    d=loc(a[2]);
    for r,_,fs in os.walk(d):
        for f in fs: print("2026-01-01 00:00:00 1 "+os.path.relpath(os.path.join(r,f),d))
''')
    (root / "bin/docker").write_text(f'#!/bin/sh\nexec {shutil.which("docker") or "/bin/true"} "$@"\n')     # pass-through: tests that need JMeter use the real Docker
    (root / "bin/shutdown").write_text(f'#!/bin/sh\necho "$@" >> {root}/shutdown_calls.log\n')
    for f in ("aws", "docker", "shutdown"):
        os.chmod(root / "bin" / f, 0o755)
    return root


def run_driver(root, run_id, extra, timeout, fake, kill_when=None):
    env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1"}
    (root / "opt/lab/results" / run_id / "_run").mkdir(parents=True, exist_ok=True)      # bench_run.sh does this before starting the unit
    cmd = ["bash", str(root / "bench_inner.sh"), run_id, "--out", str(root / "opt/lab/results")] + extra
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    t0, killed = time.time(), False
    logp = root / "opt/lab/results" / run_id / "_run" / "bench.log"
    while p.poll() is None and time.time() - t0 < timeout:
        if kill_when and not killed and logp.exists() and kill_when in logp.read_text():
            time.sleep(1.0)
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)       # same signal systemd sends on `systemctl stop lab-bench`
            killed = True
        time.sleep(0.5)
    if p.poll() is None:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        return None, "TEST TIMEOUT", killed
    return p.returncode, p.stdout.read(), killed


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))
    return ok


def start_fake(fake):
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(fake))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def post_calls(fake, path):
    return [c for c in fake.calls if c["path"] == path]


def diagnostics_checks(root, run_id, fake, label):
    rd = root / "opt/lab/results" / run_id
    summ = json.load(open(rd / "_run/bench_summary.json")) if (rd / "_run/bench_summary.json").exists() else {}
    check(f"[{label}] bench_summary.json saved with status=failed and a reason", summ.get("status") == "failed" and summ.get("reason"), str(summ.get("reason"))[:90])
    check(f"[{label}] FINALIZED marker written", (rd / "_run/FINALIZED").exists())
    check(f"[{label}] plan.json saved before the failure", (rd / "_run/plan.json").exists())
    check(f"[{label}] bench.log saved", (rd / "_run/bench.log").exists() and (rd / "_run/bench.log").stat().st_size > 0)
    s3 = root / "fake_s3"
    uploaded = [str(p.relative_to(s3)) for p in s3.rglob("*") if p.is_file()]
    check(f"[{label}] diagnostics synced to the unique S3 prefix results/{run_id}/", any(f"results/{run_id}/_run/bench.log" in u for u in uploaded) and any("bench_summary.json" in u for u in uploaded), f"{len(uploaded)} files")
    check(f"[{label}] worker evidence export requested", len(post_calls(fake, "/lab/admin/export")) >= 1)
    check(f"[{label}] WORKER shutdown requested", len(post_calls(fake, "/lab/admin/shutdown")) == 1, str(post_calls(fake, "/lab/admin/shutdown")[:1]))
    sd = (root / "shutdown_calls.log").read_text().strip() if (root / "shutdown_calls.log").exists() else ""
    check(f"[{label}] DRIVER shutdown requested (shutdown -h +2)", "-h" in sd and "+2" in sd, sd[:60])
    check(f"[{label}] S3 verification listing ran (aws s3 ls)", any('"ls"' in l for l in (root / "aws_calls.log").read_text().splitlines()))
    return summ


# ----------------------------------------------------------------------------- scenarios
def scenario_plan(bundle_root):
    print("\n== plan: plan.json is valid and the deferred sustained stage is still runnable")
    sys.path.insert(0, str(bundle_root / "jmeter"))
    import importlib
    bench = importlib.import_module("bench")
    import types
    captured = {}
    orig = bench.Bench.__init__

    def cap(self, a):
        captured["a"] = a
        orig(self, a)
    bench.Bench.__init__ = cap
    out = bundle_root.parent.parent.parent / "plan_scenario"
    shutil.rmtree(out, ignore_errors=True)
    sys.argv = ["bench.py", "--plan-only", "--worker", "127.0.0.1", "--anchor", "now", "--out", str(out), "--run-id", "plan-test",
                "--deadline-min", "215", "--export-reserve-min", "20"]
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        bench.main()
    b = bench.Bench(captured["a"])
    plan = b.plan()
    callables = [(p["id"], s["name"]) for p in plan for s in p["plan_stages"] if callable(s["args"])]
    check("plan has a deferred (callable) sustained stage", callables == [("A_cached_matched", "S_sustained")], str(callables))
    # write plan.json exactly the way Bench.run() does, by running run() far enough: reuse its dump expression through a tiny run with no worker
    pj = b.meta / "plan.json"
    try:
        b.w.status = lambda: None                                            # no worker: run() writes plan.json, then times out waiting
        b.a.proxy_timeout_min = 0.0
        try:
            b.run()
        except bench.StageFailed:
            pass
    finally:
        pass
    doc = json.load(open(pj)) if pj.exists() else None
    check("plan.json written and valid JSON", doc is not None and len(doc) == len(plan), f"{len(doc or [])} arms")
    stage = next((s for a_ in (doc or []) for s in a_["plan_stages"] if s["name"] == "S_sustained"), {})
    check("plan.json marks the deferred stage args as decided at run time", "run time" in str(stage.get("args")), str(stage.get("args"))[:70])
    check("in-memory sustained args are STILL callable after the dump", callable(next(s for a_ in plan for s in a_["plan_stages"] if s["name"] == "S_sustained")["args"]))
    # runnable: feed it matched stream data that meets the targets and check the args it produces; and the skip path when no time is left
    bench_rec = b
    arm = {"id": "A_cached_matched"}
    f = Path(__file__).resolve().parent.parent / "results-verify/r2-preload/driver"
    if f.exists():
        for c, src in ((1, "F_travel_lru"), (4, "F_tech_gpu_lru"), (8, "F_tech_gpu_global")):
            shutil.copytree(f / src, bench_rec.dir / "A_cached_matched/M_matched" / f"M_stream_c{c}")
    else:                                                                     # no real data on this machine: synthesize passing stream records
        for c in (1, 4, 8):
            d = bench_rec.dir / "A_cached_matched/M_matched" / f"M_stream_c{c}"
            d.mkdir(parents=True)
            (d / "stream.jsonl").write_text("\n".join(json.dumps({"ok": True, "status": 200, "ttft_s": 1.0, "e2e_s": 5.0, "completion_tokens": 64}) for _ in range(20)))
            json.dump({"t_start": 0, "t_end": 60}, open(d / "phase.json", "w"))
    sust = next(s for a_ in plan for s in a_["plan_stages"] if s["name"] == "S_sustained")["args"]
    bench_rec.deadline = time.time() + 215 * 60
    args = sust(arm)
    check("sustained args resolve to a real command line (60 min in 6 x 10-min epochs)", args and args[:2] == ["--sustained-minutes", "60"] and "--epoch-minutes" in args, " ".join(args or []))
    check("sustained concurrency chosen from the matched results", arm.get("sustained_choice", {}).get("concurrency") in (1, 4, 8), str(arm.get("sustained_choice", {}).get("concurrency")))
    bench_rec.deadline = time.time() + (20 + 2) * 60
    check("sustained stage is skipped (None), not crashed, when no time is left", sust(arm) is None)
    st = {"name": "S_sustained"}
    bench_rec.arm_log = []
    # run_stage with a callable that returns None must record a skip and return None, not raise
    bench_rec.deadline = time.time() + (20 + 2) * 60
    bench_rec.summary["skipped"] = []
    res = bench_rec.run_stage({"id": "A_cached_matched", "stages": []}, "S_sustained", "S", sust, 600, 600)
    check("run_stage handles the deferred stage: returns None and records the skip", res is None and bench_rec.summary["skipped"], str(bench_rec.summary["skipped"]))


def scenario_startup(root, run_id, expect_adopt=True):
    print("\n== startup: slow worker bootstrap, then adopt the resident server")
    fake = Fake(absent_s=22, loading_s=18)
    srv = start_fake(fake)
    try:
        t0 = time.time()
        rc, out, killed = run_driver(root, run_id, ["--idle-seconds", "1"], 240, fake, kill_when="adopting (no restart)")
        log = (root / "opt/lab/results" / run_id / "_run/bench.log").read_text()
        print("  --- bench.log (startup excerpt) ---")
        for l in log.splitlines()[:14]:
            print("   ", l[:170])
        check("plan.json written to the run's _run/ directory", (root / "opt/lab/results" / run_id / "_run/plan.json").exists())
        try:
            doc = json.load(open(root / "opt/lab/results" / run_id / "_run/plan.json"))
            check("plan.json is valid JSON with all 6 arms", len(doc) == 6, f"{len(doc)} arms")
        except Exception as e:                                               # noqa: BLE001
            check("plan.json is valid JSON with all 6 arms", False, str(e)[:100])
        check("no TypeError / crash during startup", "UNEXPECTED" not in log and "TypeError" not in log, "" if "UNEXPECTED" not in log else [l for l in log.splitlines() if "UNEXPECTED" in l][0][-120:])
        check("waited through the simulated bootstrap (container absent for ~22 s first)", "worker bootstrap finished" in log)
        waited = re.search(r"worker bootstrap finished.*", log)
        first_status = min((c["t"] for c in fake.calls if c["path"] == "/lab/admin/status"), default=None)
        check("it did NOT proceed while the container was still absent", "worker bootstrap finished" in log and log.index("worker bootstrap finished") < (log.index("adopting") if "adopting" in log else 10 ** 9))
        check("it waited for the still-loading server instead of restarting it", "still loading: waiting for it (no restart)" in log)
        check("it ADOPTED the resident server (no restart)", "adopting (no restart)" in log)
        check("no restart request was ever sent to the worker", len(post_calls(fake, "/lab/admin/restart")) == 0)
        gpu_t = [c["t"] for c in fake.calls if c["path"] == "/lab/gpu"]
        check("the adoption happened only after the server was healthy (first GPU sample at/after t=ready)", bool(gpu_t) and min(gpu_t) >= 22 + 18 - 0.5, f"ready at t=40s, first sample at t={min(gpu_t) if gpu_t else None}s")
        check("the run was interrupted by SIGTERM (test stop) and finalized cleanly", (root / "opt/lab/results" / run_id / "_run/FINALIZED").exists(), f"rc={rc} killed={killed}")
        check("interrupt path also requested WORKER and DRIVER shutdown", len(post_calls(fake, "/lab/admin/shutdown")) == 1 and (root / "shutdown_calls.log").exists())
    finally:
        srv.shutdown()
        srv.server_close()


def scenario_bootfail(root, run_id):
    print("\n== bootfail: the worker never starts its boot server -> fail closed")
    fake = Fake(absent_s=0, loading_s=0, never_boots=True)
    srv = start_fake(fake)
    try:
        rc, out, _ = run_driver(root, run_id, ["--boot-timeout-min", "0.4", "--idle-seconds", "1"], 120, fake)
        log = (root / "opt/lab/results" / run_id / "_run/bench.log").read_text()
        print("  --- last bench.log lines ---")
        for l in log.splitlines()[-6:]:
            print("   ", l[:170])
        check("exit code is non-zero (failure is visible to systemd)", rc not in (0, None), f"rc={rc}")
        check("failure reason names the bootstrap timeout", "did not start the boot server" in log)
        diagnostics_checks(root, run_id, fake, "bootfail")
    finally:
        srv.shutdown()
        srv.server_close()


def scenario_slowboot(root, run_id):
    print("\n== slowboot: proxy is up but the bundle is not extracted yet (HTTP 503) for longer than the limit the failed run used (scaled: 0.25 min limit vs 40 s)")
    fake = Fake(absent_s=0, loading_s=0, bundle_missing_s=40)
    srv = start_fake(fake)
    try:
        rc, out, killed = run_driver(root, run_id, ["--idle-seconds", "1", "--proxy-timeout-min", "2"], 180, fake, kill_when="adopting (no restart)")
        log = (root / "opt/lab/results" / run_id / "_run/bench.log").read_text()
        print("  --- bench.log (excerpt) ---")
        for l in log.splitlines()[:8]:
            print("   ", l[:200])
        sp = [c for c in fake.calls if c["path"] == "/lab/admin/status"]
        n503_window = [c for c in sp if c["t"] < 40]
        check("it kept waiting through 40 s of HTTP 503 'bundle not staged'", len(n503_window) >= 3 and "worker not ready" not in log, f"{len(n503_window)} status polls during the 503 window")
        check("it said WHY it was waiting (proxy up, bundle not extracted yet)", "bundle is not extracted yet" in log or "still bootstrapping" in log)
        check("then it proceeded: boot server found and adopted", "adopting (no restart)" in log)
    finally:
        srv.shutdown()
        srv.server_close()


def scenario_neverbundle(root, run_id):
    print("\n== neverbundle: the bundle never arrives -> fail closed, and the worker is still told to shut down")
    fake = Fake(absent_s=0, loading_s=0, bundle_missing_s=10 ** 6)
    srv = start_fake(fake)
    try:
        rc, out, _ = run_driver(root, run_id, ["--idle-seconds", "1", "--proxy-timeout-min", "0.3"], 120, fake)
        log = (root / "opt/lab/results" / run_id / "_run/bench.log").read_text()
        print("  --- last bench.log lines ---")
        for l in log.splitlines()[-5:]:
            print("   ", l[:200])
        check("exit non-zero with a reason naming the last HTTP answer", rc not in (0, None) and "worker not ready after" in log and "HTTP 503" in log, f"rc={rc}")
        check("worker shutdown was still requested", len(post_calls(fake, "/lab/admin/shutdown")) >= 1)
        check("driver shutdown was requested", (root / "shutdown_calls.log").exists())
    finally:
        srv.shutdown()
        srv.server_close()


def scenario_realproxy(root):
    print("\n== realproxy: the REAL lab_proxy.py with no bundle on the worker: shutdown must still work")
    import urllib.request, urllib.error
    src = Path(__file__).resolve().parent.parent / "terraform/qwen4-moe/lab/lab_proxy.py"
    box = root / "worker_fs"
    (box / "trace").mkdir(parents=True)
    (box / "lab_ui.html").write_text("<html></html>")
    (box / "bin").mkdir()
    (box / "bin/systemd-run").write_text(f'#!/bin/sh\necho "$@" >> {box}/systemd_run.log\n')
    (box / "bin/nvidia-smi").write_text('#!/bin/sh\necho "100, 46068, 0, 70"\n')
    for f in ("systemd-run", "nvidia-smi"):
        os.chmod(box / "bin" / f, 0o755)
    code = src.read_text().replace('"/opt/lab', f'"{box}').replace("/opt/lab/trace", f"{box}/trace").replace("/opt/lab/plugin/ops", f"{box}/plugin_ops_missing")
    (box / "lab_proxy.py").write_text(code.replace(f"{box}/lab_ui.html", f"{box}/lab_ui.html"))
    env = {**os.environ, "PATH": f"{box}/bin:{os.environ['PATH']}", "LAB_ADMIN": "1", "LAB_PROXY_BIND": "127.0.0.1"}
    code_txt = (box / "lab_proxy.py").read_text().replace("ThreadingHTTPServer((bind, 8080), H)", "ThreadingHTTPServer((bind, 18081), H)")
    (box / "lab_proxy.py").write_text(code_txt)
    p = subprocess.Popen([sys.executable, str(box / "lab_proxy.py")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen("http://127.0.0.1:18081/healthz", timeout=2)
            except urllib.error.HTTPError:
                break
            except OSError:
                time.sleep(0.25)
        def call(method, path, body=None):
            req = urllib.request.Request("http://127.0.0.1:18081" + path, method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read() or b"{}")
        c, b = call("GET", "/lab/admin/status")
        check("with no bundle, /lab/admin/status answers 503 'lab_admin not available' (what the failed run saw)", c == 503 and "lab_admin" in str(b), f"{c} {str(b)[:80]}")
        c, b = call("POST", "/lab/admin/shutdown", {"delay_s": 60})
        log = (box / "systemd_run.log").read_text() if (box / "systemd_run.log").exists() else ""
        check("with no bundle, /lab/admin/shutdown STILL answers 200", c == 200 and b.get("ok") is True, f"{c} {b}")
        check("and it scheduled the poweroff (systemd-run ... --on-active=60s /usr/sbin/poweroff)", "--on-active=60s" in log and "/usr/sbin/poweroff" in log, log.strip()[:90])
        c, b = call("POST", "/lab/admin/restart", {"mode": "cached"})
        check("other admin routes stay unavailable without the bundle (fail closed)", c == 503, f"{c}")
    finally:
        p.terminate()


def scenario_armfail(root, run_id):
    print("\n== armfail: server adopted but inference fails -> fail closed with an arm record")
    fake = Fake(absent_s=2, loading_s=2, chat_ok=False)
    srv = start_fake(fake)
    try:
        rc, out, _ = run_driver(root, run_id, ["--idle-seconds", "1"], 180, fake)
        log = (root / "opt/lab/results" / run_id / "_run/bench.log").read_text()
        print("  --- last bench.log lines ---")
        for l in log.splitlines()[-6:]:
            print("   ", l[:170])
        check("exit code is non-zero", rc not in (0, None), f"rc={rc}")
        check("adopted the server, then the smoke test failed", "adopting (no restart)" in log and "smoke test" in log.lower())
        diagnostics_checks(root, run_id, fake, "armfail")
        armj = root / "opt/lab/results" / run_id / "A_resident_matched/arm.json"
        check("arm.json written with status=failed", armj.exists() and json.load(open(armj)).get("status") == "failed")
        check("failed-arm record uploaded to S3", any(str(p).endswith("A_resident_matched/driver/arm.json") for p in (root / "fake_s3").rglob("*")))
    finally:
        srv.shutdown()
        srv.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--driver-script", required=True)
    ap.add_argument("--scenario", default="all", choices=["all", "plan", "startup", "bootfail", "armfail", "slowboot", "neverbundle", "realproxy"])
    ap.add_argument("--sandbox", default="/tmp/bench_startup_sandbox")
    a = ap.parse_args()
    sc = a.scenario
    base = Path(a.sandbox)
    shutil.rmtree(base, ignore_errors=True)
    if sc in ("all", "plan"):
        root = build_sandbox(base / "plan", a.bundle, a.driver_script)
        scenario_plan(root / "opt/lab/bundle")
    if sc in ("all", "startup"):
        scenario_startup(build_sandbox(base / "startup", a.bundle, a.driver_script), "bench-test-startup")
    if sc in ("all", "bootfail"):
        scenario_bootfail(build_sandbox(base / "bootfail", a.bundle, a.driver_script), "bench-test-bootfail")
    if sc in ("all", "slowboot"):
        scenario_slowboot(build_sandbox(base / "slowboot", a.bundle, a.driver_script), "bench-test-slowboot")
    if sc in ("all", "neverbundle"):
        scenario_neverbundle(build_sandbox(base / "neverbundle", a.bundle, a.driver_script), "bench-test-neverbundle")
    if sc in ("all", "realproxy"):
        scenario_realproxy(build_sandbox(base / "realproxy", a.bundle, a.driver_script))
    if sc in ("all", "armfail"):
        scenario_armfail(build_sandbox(base / "armfail", a.bundle, a.driver_script), "bench-test-armfail")
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
