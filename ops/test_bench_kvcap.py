#!/usr/bin/env python3
"""Local test of the kvcap plan through the SAME entry point the EC2 driver uses (bench_inner.sh -> bench.py from the bundle), scaled in time.

    python3 ops/test_bench_kvcap.py --bundle build/lab_bundle.tgz --driver-script <rendered driver.sh>

The fake worker models what matters for the tuning logic: VRAM = non-KV footprint of the mode + KV allocation; the server CRASHES when a long
prompt arrives while the KV allocation is above a per-mode stable limit; restart takes a couple of seconds. Real: bench.py, run_experiments.py,
stream_probe, benchlib, the JMeter container (sustained stage), the shims for aws/docker/shutdown. Nothing touches AWS.

Checks: both modes tuned under the SAME budget; resident steps down after stress crashes and lands on a stable KV; cached (stable higher up) lands
on its own larger KV; peak VRAM <= budget for both; per-mode sweep and sustained stage run; sustained concurrency chosen from that arm's own sweep;
epochs last their full length; results uploaded per arm; both instances shut down at the end.
"""
import argparse
import json
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench_startup as T  # noqa: E402  (sandbox + driver runner reused)

NONKV = {"resident-eager": 24570, "cached": 24332}        # MiB besides KV, at max_seqs 64 (shape of the real measurements)
BOOT_NONKV16 = 24450
STABLE_MAX = {"resident-eager": 19300, "cached": 20200}   # KV above this crashes the server on a long prompt
START_MAX = 21000                                         # KV above this fails to start
TOK_PER_MIB = 294281 / 10240


class Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []
        self.cfg = {"mode": "resident-eager", "kv_mib": "", "kv_default_bytes": str(10240 * 1048576), "gpu_util": "0.92", "max_seqs": "16", "max_len": "8192",
                    "gpu_slots": "64", "host_mib": "192", "layers": "none", "host_policy": "victim", "prefix_caching": "off"}
        self.t_start = time.time() - 600
        self.ready_at = self.t_start
        self.state = "running"                     # running | exited
        self.offloaded = 0
        self.restarts = []

    def kv(self):
        return int(self.cfg["kv_mib"]) if self.cfg["kv_mib"] else 10240

    def healthy(self):
        return self.state == "running" and time.time() >= self.ready_at

    def used(self):
        if not self.healthy():
            return 0.0
        base = BOOT_NONKV16 if self.cfg["max_seqs"] == "16" else NONKV[self.cfg["mode"]]
        return float(base + self.kv())

    def status(self):
        started = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.t_start)) + ".000000000Z"
        return {"ts": time.time(), "mode": self.cfg["mode"], "config": self.cfg, "restart_request": None,
                "container": {"state": self.state, "started_at": started, "exit_code": 0 if self.state == "running" else 137},
                "healthy": self.healthy(), "kv_tokens": int(self.kv() * TOK_PER_MIB) if self.healthy() else None, "uptime_s": 900}

    def restart(self, body):
        mode, kv = body["mode"], int(body.get("kv_mib") or 10240)
        with self.lock:
            self.restarts.append({"t": round(time.time(), 1), "mode": mode, "kv_mib": kv})
            self.cfg = {**self.cfg, "mode": mode, "kv_mib": str(kv), "max_seqs": str(body.get("max_seqs", 16)), "gpu_util": str(body.get("gpu_util", 0.92)),
                        "layers": str(body.get("layers", "none")) if mode == "cached" else "none"}
            self.t_start = time.time()
            if kv > START_MAX:
                self.state, self.ready_at = "exited", time.time()          # fails to start (out of memory)
            else:
                self.state, self.ready_at = "running", time.time() + 2.0
            self.offloaded = 0


def make_handler(w):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with w.lock:
                w.calls.append((time.time(), "GET", self.path))
            if self.path == "/lab/admin/status":
                self._send(200, w.status())
            elif self.path == "/lab/gpu":
                self._send(200, {"memory_used_mib": w.used(), "memory_total_mib": 46068.0, "util_gpu_pct": 0.0, "power_w": 70.0})
            elif self.path == "/lab/metrics":
                lay = {"0": {"cache": {"by_origin": {o: {k: 0 for k in ("s3_gets", "s3_bytes", "gpu_hits", "gpu_misses", "host_hits", "host_misses", "bypass_loads")}
                                                     for o in ("startup", "preload", "inference")}}, "stats": {"inference": {}}}} if w.cfg["mode"] == "cached" else {}
                self._send(200, {"mode": w.cfg["mode"], "activity": {"apply_offloaded": w.offloaded}, "layers": lay, "gpu_nvidia_smi": {"memory_used_mib": w.used()}})
            elif self.path.startswith("/v1/models"):
                self._send(200, {"data": [{"id": "qwen4-int4"}]})
            elif self.path == "/healthz":
                self._send(200 if w.healthy() else 503, b"x")
            else:
                self._send(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = {}
            with w.lock:
                w.calls.append((time.time(), "POST", self.path))
            if self.path == "/lab/admin/restart":
                w.restart(body)
                self._send(200, {"ok": True, "request_ts": time.time()})
            elif self.path == "/lab/admin/verify":
                self._send(200, {"ok": True, "go": True, "returncode": 0, "output": "PASS all\nINFO  generated-text agreement (NOT a gate): identical\nGO"})
            elif self.path in ("/lab/admin/export", "/lab/admin/shutdown", "/lab/phase", "/lab/control"):
                self._send(200, {"ok": True})
            elif self.path == "/v1/chat/completions":
                text = json.dumps(body.get("messages", ""))
                if not w.healthy():
                    self._send(503, {"error": "server not ready or crashed"})
                    return
                if len(text) > 6000 and w.kv() > STABLE_MAX[w.cfg["mode"]]:
                    w.state = "exited"                                        # the engine dies under a long prompt: this KV is not stable
                    self._send(500, {"error": "CUDA out of memory (simulated)"})
                    return
                if w.cfg["mode"] == "cached":
                    w.offloaded += 1
                time.sleep(0.15 if len(text) < 6000 else 0.4)
                usage = {"prompt_tokens": 40, "completion_tokens": 64}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for tok in ("The", " answer", " ANSWER: 1"):
                        self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) + "\n\n").encode())
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._send(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage})
            else:
                self._send(404, {})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--driver-script", required=True)
    ap.add_argument("--sandbox", default="/tmp/bench_kvcap_sandbox")
    a = ap.parse_args()
    root = T.build_sandbox(a.sandbox, a.bundle, a.driver_script)
    w = Worker()
    srv = ThreadingHTTPServer(("0.0.0.0", T.PORT), make_handler(w))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    run_id = "bench-test-kvcap"
    extra = ["--plan", "kvcap", "--idle-seconds", "1", "--jmeter-host", "host.docker.internal", "--jmeter-image", "moe-lab-jmeter",
             "--deadline-min", "230", "--export-reserve-min", "20", "--vram-budget-mib", "44800", "--boot-timeout-min", "1", "--restart-timeout-min", "2",
             "--ladder-kv", "1,4,8", "--kv-per-conc", "3", "--kv-min-n", "6", "--kv-max-n", "12", "--stress-conc", "4", "--stress-n", "8", "--stress-timeout-min", "3",
             "--sustained-min", "2", "--epoch-min", "1", "--quality-max-tokens", "64", "--slo-ttft-s", "3", "--slo-e2e-s", "12", "--max-tokens", "64"]
    t0 = time.time()
    rc, out, _ = T.run_driver(root, run_id, extra, 1500, w)
    wall = time.time() - t0
    rd = root / "opt/lab/results" / run_id
    log = (rd / "_run/bench.log").read_text() if (rd / "_run/bench.log").exists() else ""
    print("--- bench.log (tuning + results excerpt) ---")
    for l in log.splitlines():
        if any(k in l for k in ("tune", "tuned", "sustained:", "ARM", "FATAL", "UNEXPECTED", "gate", "FINALIZE", "poweroff")):
            print("  ", l[:210])
    print(f"--- driver finished rc={rc} in {wall:.0f}s; restarts: {[(r['mode'], r['kv_mib']) for r in w.restarts]}")

    def jl(p):
        return json.load(open(p)) if Path(p).exists() else {}

    res, cac = jl(rd / "T_resident/arm.json"), jl(rd / "T_cached/arm.json")
    B = 44800
    T.check("run finished and was finalized as completed", jl(rd / "_run/bench_summary.json").get("status") == "completed", str(jl(rd / "_run/bench_summary.json").get("status")))
    T.check("exit code 0", rc == 0, f"rc={rc}")
    for name, arm, stable in (("resident", res, STABLE_MAX["resident-eager"]), ("cached", cac, STABLE_MAX["cached"])):
        tu = arm.get("tuning", {})
        fin = tu.get("final", {})
        outcomes = [x.get("outcome") for x in tu.get("attempts", [])]
        T.check(f"[{name}] tuned under the shared budget {B} MiB", tu.get("budget_mib") == B)
        T.check(f"[{name}] final KV is stable (<= {stable} MiB) and recorded with tokens", fin.get("kv_mib") is not None and fin["kv_mib"] <= stable and fin.get("kv_tokens"), f"KV {fin.get('kv_mib')} MiB = {fin.get('kv_tokens')} tokens; attempts {outcomes}")
        T.check(f"[{name}] stress peak and all-stage peak VRAM within budget", fin.get("stress_peak_mib", 1e9) <= B and fin.get("within_budget") is True, f"stress peak {fin.get('stress_peak_mib')}, all-stage peak {fin.get('peak_vram_mib_all_stages')}")
        T.check(f"[{name}] KV is the LARGEST stable one under the budget (within one 512 MiB step of the budget limit or of the stable limit)",
                fin.get("kv_mib") is not None and ((fin.get("peak_vram_mib_all_stages") or 0) >= B - 700 or fin["kv_mib"] >= stable - 600), f"headroom {B - (fin.get('peak_vram_mib_all_stages') or 0):.0f} MiB")
        sc = arm.get("sustained_choice", {})
        T.check(f"[{name}] sustained concurrency came from this arm's own sweep", sc.get("concurrency") in (1, 4, 8) and not sc.get("diagnostic"), str(sc.get("concurrency")))
        ss = jl(rd / f"T_{'resident' if name == 'resident' else 'cached'}/S_sustained/sustained_summary.json")
        T.check(f"[{name}] sustained epochs lasted full length, none short", ss.get("full_length_reached") is True and ss.get("short_epochs") == [], f"{ss.get('loaded_minutes')} min, epochs {[e['wall_s'] for e in ss.get('epochs', [])]}")
        T.check(f"[{name}] quality stage ran", (rd / f"T_{'resident' if name == 'resident' else 'cached'}/Q_quality/Q_quality/quality.json").exists())
        T.check(f"[{name}] arm record uploaded to S3 (fake)", any(str(p).endswith(f"T_{'resident' if name == 'resident' else 'cached'}/driver/arm.json") for p in (root / "fake_s3").rglob("*")))
    T.check("resident was stepped down after stress crashes (more than one start)", len(res.get("tuning", {}).get("attempts", [])) >= 2, str([x.get("outcome") for x in res.get("tuning", {}).get("attempts", [])]))
    T.check("cached used the measured resident non-KV footprint minus the expected saving as its start estimate", "measured resident non-KV" in str(cac.get("tuning", {}).get("estimate")), str(cac.get("tuning", {}).get("estimate"))[:90])
    T.check("the two modes ended with DIFFERENT KV allocations under the same budget", res.get("tuning", {}).get("final", {}).get("kv_mib") != cac.get("tuning", {}).get("final", {}).get("kv_mib"),
            f"resident {res.get('tuning', {}).get('final', {}).get('kv_mib')} vs cached {cac.get('tuning', {}).get('final', {}).get('kv_mib')}")
    T.check("both instances shut down at the end", sum(1 for c in w.calls if c[1] == "POST" and c[2] == "/lab/admin/shutdown") == 1 and (root / "shutdown_calls.log").exists())
    bad = [n for n, ok in T.RESULTS if not ok]
    print(f"\n{len(T.RESULTS) - len(bad)}/{len(T.RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    srv.shutdown()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
