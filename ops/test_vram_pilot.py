#!/usr/bin/env python3
"""Local test of the VRAM-to-compute pilot (bench.py --plan vram) against a FAKE worker. Code paths and gating only; no GPU, no CUDA.

    python3 ops/test_vram_pilot.py --metrics-dir results-s3/<slots run>/SC_224/driver [--scenario kvbound|not_kvbound]

Real: bench.py + vram_bench.py, allayer_run.py (open-loop streaming runner + telemetry), allayer_workload.py (long-context mix), allayer_checks.py.
Fake: the worker proxy on 127.0.0.1:8080. Its latency model: a request needs prompt+max_tokens/2 tokens of KV; admission waits while in-flight KV
would exceed capacity (kv_mib x measured tokens/MiB) -> a small KV allocation queues, a large one does not (scenario kvbound). In not_kvbound the
capacity is ignored, so the proof gate must stop the run before any offload arm. Cache snapshots for cached arms are REAL documents from an earlier GPU run.
"""
import argparse
import datetime
import json
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOK_PER_MIB = 706087 / 16384
NONKV = {"resident-eager": 24617, 224: 23937, 192: 21089}


class S:
    scen, scen_cap, m_start, m_final = "kvbound", "kvbound", None, None
    cfg = {"mode": "resident-eager", "kv": "fixed", "kv_mib": "16384", "max_seqs": "128", "max_len": "36864", "gpu_slots": "64", "host_mib": "192", "layers": "none", "host_policy": "authoritative"}
    started = time.time() - 600
    ready_at = 0.0
    lock = threading.Condition()
    inflight_tok, running, waiting = 0, 0, 0
    calls, ctrl, served = [], None, False

    @classmethod
    def cap(cls):
        return float(cls.cfg["kv_mib"]) * TOK_PER_MIB

    @classmethod
    def nonkv(cls):
        return NONKV["resident-eager"] if cls.cfg["mode"] != "cached" else NONKV[int(cls.cfg["gpu_slots"])]


def iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        r = self.path.partition("?")[0]
        S.calls.append(("GET", r))
        if r == "/lab/admin/status":
            ready = time.time() >= S.ready_at
            return self._json(200, {"mode": S.cfg["mode"], "config": S.cfg, "healthy": ready, "kv_tokens": int(S.cap()) if ready else None, "uptime_s": 1000.0,
                                    "container": {"state": "running", "started_at": iso(S.started), "exit_code": None}})
        if r == "/lab/gpu":
            return self._json(200, {"memory_used_mib": S.nonkv() + float(S.cfg["kv_mib"]), "memory_total_mib": 46068, "util_gpu_pct": 50})
        if r == "/lab/admin/host_mem":
            return self._json(200, {"MemTotal_kib": 64900000, "MemAvailable_kib": 21000000, "container_rss_mib": 43000.0})
        if r == "/lab/admin/vllm_metrics":
            with S.lock:
                use = min(1.0, S.inflight_tok / S.cap())
                return self._json(200, {"samples": {"vllm:num_requests_running": float(S.running), "vllm:num_requests_waiting": float(S.waiting), "vllm:kv_cache_usage_perc": use}})
        if r == "/lab/metrics":
            if S.cfg["mode"] != "cached":
                return self._json(200, {"mode": "resident", "activity": {"apply_offloaded": 0, "apply_other_layers": 0, "apply_total": 0}, "layers": {}, "selftest": {}})
            return self._json(200, S.m_final if (S.ctrl == "snapshot" or S.served) else S.m_start)
        return self._json(404, {"error": r})

    def do_POST(self):
        r = self.path.partition("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        S.calls.append(("POST", r, body.get("mode") or body.get("cmd")))
        if r == "/lab/admin/restart":
            S.cfg = {"mode": body["mode"], "kv": "fixed", "kv_mib": str(body.get("kv_mib", 16384)), "max_seqs": str(body.get("max_seqs")), "max_len": str(body.get("max_len")),
                     "gpu_slots": str(body.get("gpu_slots", 64)), "host_mib": str(body.get("host_mib", 192)), "layers": str(body.get("layers", "none")),
                     "host_policy": "victim" if S.scen == "victim_policy" else "authoritative"}
            S.started, S.ready_at, S.ctrl, S.served = time.time(), time.time() + 3, None, False
            return self._json(200, {"ok": True})
        if r == "/lab/admin/verify":
            return self._json(200, {"go": True, "output": "GO"})
        if r in ("/lab/admin/export", "/lab/admin/shutdown"):
            return self._json(200, {"ok": True})
        if r == "/lab/control":
            S.ctrl = body.get("cmd") if body.get("cmd") == "snapshot" else (None if body.get("cmd") == "reset_counters" else S.ctrl)
            if body.get("cmd") == "reset_counters":
                S.served = False
            return self._json(200, {"ok": True})
        if r == "/v1/chat/completions":
            return self.chat(body)
        return self._json(404, {"error": r})

    def chat(self, b):
        text = b["messages"][-1]["content"]
        need = int(len(text) / 4.6 + b.get("max_tokens", 64) / 2)
        k = min(int(b.get("max_tokens", 16)), 30)
        slow = S.cfg["mode"] == "cached"
        if slow:
            S.served = True
        with S.lock:
            S.waiting += 1
            while S.scen_cap == "kvbound" and S.inflight_tok + need > S.cap() and S.inflight_tok > 0:
                S.lock.wait(0.2)
            S.waiting -= 1
            S.inflight_tok += need
            S.running += 1
        try:
            time.sleep(0.2 + len(text) / 4.6 * (0.00008 if not slow else 0.00012))
            if not b.get("stream"):
                body = json.dumps({"choices": [{"message": {"content": "42"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for _ in range(k):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                self.wfile.flush()
                time.sleep(0.012 if not slow else (0.4 if S.scen == "fixed_misses" else 0.02))
            self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":%d}}\n\ndata: [DONE]\n\n' % k)
            self.wfile.flush()
            self.close_connection = True
        finally:
            with S.lock:
                S.inflight_tok -= need
                S.running -= 1
                S.lock.notify_all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--reuse", default="", help="local bench_summary.json with completed R_big/R_tight to reuse (tests --vr-reuse-resident)")
    ap.add_argument("--scenario", default="kvbound", choices=["kvbound", "not_kvbound", "victim_policy", "fixed_misses"])
    a = ap.parse_args()
    md = Path(a.metrics_dir)
    S.scen_cap = "kvbound" if a.scenario in ("victim_policy", "fixed_misses") else a.scenario
    S.scen, S.m_start, S.m_final = a.scenario, json.load(open(md / "metrics_after_start.json")), json.load(open(md / "metrics_final.json"))
    srv = ThreadingHTTPServer(("127.0.0.1", 8080), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = Path(tempfile.mkdtemp(prefix="vramtest-"))
    argv = [sys.executable, str(ROOT / "jmeter" / "bench.py"), "--plan", "vram", "--worker", "127.0.0.1", "--out", str(out), "--run-id", "vramtest", "--deadline-min", "60",
            "--export-reserve-min", "1", "--no-shutdown", "--anchor", "now", "--idle-seconds", "1", "--vr-ladder", "1,2,4,6", "--vr-rung-s", "10", "--vr-req-timeout-s", "40"]
    if a.scenario == "fixed_misses":
        argv += ["--vr-arms", "R_tight,O224_fixed,O224_use,R_big", "--vr-slots", "224", "--vr-use-ungated", "1", "--vr-force", "1"]
    if a.reuse:
        argv += ["--vr-reuse-resident", a.reuse, "--vr-slots", "192,224"]
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, timeout=1500)
    summ = json.load(open(out / "vramtest" / "_run" / "bench_summary.json"))
    arms = {x["id"]: x for x in summ["arms"]}
    skipped = {x.get("arm") for x in summ["skipped"]}
    checks = []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
    chk("bench exited 0 and completed" if a.scenario != "victim_policy" else "bench exited non-zero (expected)", (r.returncode == 0 and summ["status"] == "completed") if a.scenario != "victim_policy" else r.returncode != 0, f"rc={r.returncode} {summ.get('fatal')} {r.stdout[-300:]}{r.stderr[-300:]}")
    chk("R_big and R_tight ran with ladder rows", all(len((arms.get(i) or {}).get("B_rungs") or []) == 4 for i in ("R_big", "R_tight")), {i: len((arms.get(i) or {}).get("B_rungs") or []) for i in ("R_big", "R_tight")})
    chk("quality summary recorded for R_big", "short" in ((arms.get("R_big") or {}).get("quality") or {}), (arms.get("R_big") or {}).get("quality"))
    proof = summ.get("proof") or {}
    if a.scenario == "kvbound":
        chk("proof gate PROVEN (tight queues/KV-full where big qualifies)", proof.get("proven") is True, proof)
        chk("tight qualifies on fewer rungs than big", ((arms["R_tight"].get("qualifying") or {}).get("rung", -1)) < ((arms["R_big"].get("qualifying") or {}).get("rung", -1)), [arms["R_tight"].get("qualifying"), arms["R_big"].get("qualifying")])
        chk("O224_fixed ran with measured idle VRAM and per-phase window totals", "phase_totals" in arms.get("O224_fixed", {}) and arms["O224_fixed"].get("idle_vram_mib"), list(arms))
        use = arms.get("O224_use") or {}
        chk("O224_use KV = tight + measured reclaimed - margin (680 - 512 -> 2048+168)", use.get("restart", {}).get("kv_mib") == 2048 + (24617 - 2048 - (23937 - 2048)) - 512, use.get("restart"))
        chk("O224_use recorded reclaimed_mib_measured == 680", use.get("reclaimed_mib_measured") == 680, use.get("reclaimed_mib_measured"))
        chk("a gated offload arm was either run or skipped with a reason", all((i in arms) or (i in skipped) for i in ("O224_fixed", "O224_use", "O192_fixed", "O192_use")), [list(arms), skipped])
    elif a.scenario == "fixed_misses":
        order = [x["id"] for x in summ["arms"]]
        chk("arm order is R_tight, O224_fixed, O224_use, R_big", order == ["R_tight", "O224_fixed", "O224_use", "R_big"], order)
        chk("O224_fixed qualified on no rung (the case the old gate skipped)", not (arms["O224_fixed"].get("qualifying")), arms["O224_fixed"].get("qualifying"))
        use = arms.get("O224_use") or {}
        chk("O224_use RAN anyway and has ladder rows", len(use.get("B_rungs") or []) == 4 and use.get("status") == "ok", use.get("status"))
        chk("O224_use KV = tight + measured reclaimed - margin", use.get("restart", {}).get("kv_mib") == 2048 + (arms["R_tight"]["idle_vram_mib"] - 2048 - (arms["O224_fixed"]["idle_vram_mib"] - 2048)) - 512, use.get("restart"))
        chk("proof recomputed at the end (R_big ran last)", (summ.get("proof") or {}).get("big_qualifying") is not None, summ.get("proof"))
        chk("nothing skipped", not summ["skipped"], summ["skipped"])
    elif a.scenario == "victim_policy":
        chk("wrong host_policy: run failed fast in the offload prep, before any ladder", summ["status"] == "failed" and "authoritative" in (summ.get("fatal") or ""), summ.get("fatal"))
        chk("the failing offload arm has no ladder rows", not (arms.get("O224_fixed") or {}).get("B_rungs"), list(arms))
    else:
        chk("proof gate NOT proven (KV-insensitive workload)", proof.get("proven") is False, proof)
        chk("no offload arm ran, all skipped by the gate", not any(i.startswith("O") for i in arms) and {"O224_fixed", "O224_use", "O192_fixed", "O192_use"} <= skipped, [list(arms), skipped])
    srv.shutdown()
    bad = [c for c in checks if not c[1]]
    for n, ok, d in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {n}" + ("" if ok else f"   {str(d)[:600]}"))
    print(f"\n{a.scenario}: {len(checks) - len(bad)}/{len(checks)} passed in {time.time() - t0:.0f}s; out {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
