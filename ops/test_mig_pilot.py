#!/usr/bin/env python3
"""Local test of the MIG packing pilot orchestration (bench.py --plan mig) against a FAKE worker. Code paths only.

    python3 ops/test_mig_pilot.py --metrics-dir results-s3/<slots run>/SC_224/driver [--scenario ok|resident_nofit]

Real: bench.py + mig_bench.py, allayer_run.py (multi-replica open-loop runner + telemetry), allayer_workload.py, allayer_checks.py.
Fake: the worker proxy on 127.0.0.1:8080 (admin + MIG + replica routes) and two streaming vLLM replicas on 127.0.0.1:8001/8002.
Cached-replica cache snapshots are REAL documents from an earlier GPU run, so the coverage / host-RAM / window checks parse real data.
This does NOT test nvidia-smi, MIG, docker device flags or vLLM on a slice: those exist only on the GPU.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class State:
    def __init__(self, scen, m_start, m_final):
        self.scen, self.m_start, self.m_final = scen, m_start, m_final
        self.mig = "Disabled"
        self.replicas = {}            # name -> {"spec", "polls", "state"}
        self.calls = []
        self.ctrl = {}


def make_proxy(S):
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
            route, _, q = self.path.partition("?")
            S.calls.append(("GET", route))
            if route == "/lab/admin/status":
                return self._json(200, {"container": {"state": "running"}, "healthy": True, "mode": "resident-eager"})
            if route == "/lab/admin/mig":
                devs = [{"profile": "3g.40gb", "index": i, "uuid": f"MIG-{i}aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "total_mib": 40192} for i in range(2)] if S.mig == "Enabled" else []
                return self._json(200, {"mig_current": S.mig, "mig_pending": S.mig, "mig_devices": devs})
            if route == "/lab/admin/replicas":
                out = {}
                for n, r in S.replicas.items():
                    r["polls"] += 1
                    nofit = S.scen == "resident_nofit" and S.mig == "Enabled" and r["spec"]["mode"] == "resident-eager"
                    st = "exited" if nofit and r["polls"] > 1 else "running"
                    out[n] = {"container": {"state": st}, "healthy": (r["polls"] > 1 and not nofit), "port": 8000 + int(n[1]),
                              "log": {"kv_tokens": 400000 if S.mig == "Enabled" else 1500000, **({"cuda_oom": "CUDA out of memory"} if nofit and r["polls"] > 1 else {})}}
                return self._json(200, {"replicas": out})
            if route == "/lab/admin/replica_metrics":
                n = q.split("=")[1]
                r = S.replicas.get(n)
                if not r or r["spec"]["mode"] != "cached":
                    return self._json(200, {"mode": "resident"})
                return self._json(200, S.m_final if S.ctrl.get(n) == "snapshot" else S.m_start)
            if route == "/lab/admin/gpu_mem":
                mig = [{"uuid": f"MIG-{i}aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "used_mib": 30000 + i, "total_mib": 40192} for i in range(len(S.replicas))] if S.mig == "Enabled" else []
                return self._json(200, {"memory_used_mib": 60000 if S.mig == "Enabled" else 70000, "memory_total_mib": 81559, "mig": mig})
            if route == "/lab/admin/host_mem_all":
                return self._json(200, {"MemTotal_kib": 260000000, "MemAvailable_kib": 180000000, "containers_rss_mib": {f"lab-{n}": 30000.0 for n in S.replicas}})
            if route == "/lab/admin/smi_text":
                return self._json(200, {"q": "fake nvidia-smi -q", "table": "fake table"})
            if route == "/lab/admin/vllm_metrics":
                return self._json(200, {"samples": {"vllm:num_requests_running": 1.0, "vllm:num_requests_waiting": 0.0, "vllm:kv_cache_usage_perc": 0.1}})
            if route in ("/lab/gpu",):
                return self._json(200, {"memory_used_mib": 1})
            return self._json(404, {"error": route})

        def do_POST(self):
            route = self.path.partition("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            S.calls.append(("POST", route, body.get("action") or body.get("cmd")))
            if route == "/lab/admin/mig":
                if body["action"] == "enable":
                    S.mig = "Enabled"
                    return self._json(200, {"ok": True, "current": "Enabled", "pending": "Enabled"})
                if body["action"] == "create":
                    devs = [{"profile": body["profile"], "index": i, "uuid": f"MIG-{i}aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "total_mib": 40192} for i in range(body["count"])]
                    return self._json(200, {"ok": True, "devices": devs})
                return self._json(200, {"ok": True})
            if route == "/lab/admin/replicas":
                if body["action"] == "start":
                    S.replicas = {r["name"]: {"spec": r, "polls": 0} for r in body["replicas"]}
                    S.ctrl = {}
                    return self._json(200, {"ok": True, "replicas": [{"name": r["name"], "rc": 0} for r in body["replicas"]]})
                if body["action"] == "stop":
                    S.replicas = {}
                return self._json(200, {"ok": True})
            if route == "/lab/admin/replica_control":
                S.ctrl[body["name"]] = body["cmd"]
                return self._json(200, {"ok": True})
            if route in ("/lab/admin/sampler", "/lab/admin/export", "/lab/admin/shutdown"):
                return self._json(200, {"ok": True})
            return self._json(404, {"error": route})
    return H


class VLLM(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        b = json.loads(self.rfile.read(n))
        k = min(int(b.get("max_tokens", 16)), 24)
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
        time.sleep(0.05)
        for _ in range(k):
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":%d}}\n\ndata: [DONE]\n\n' % k)
        self.wfile.flush()
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--scenario", default="ok", choices=["ok", "resident_nofit"])
    a = ap.parse_args()
    md = Path(a.metrics_dir)
    S = State(a.scenario, json.load(open(md / "metrics_after_start.json")), json.load(open(md / "metrics_final.json")))
    servers = [ThreadingHTTPServer(("127.0.0.1", 8080), make_proxy(S))] + [ThreadingHTTPServer(("127.0.0.1", p), VLLM) for p in (8001, 8002)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    out = Path(tempfile.mkdtemp(prefix="migtest-"))
    argv = [sys.executable, str(ROOT / "jmeter" / "bench.py"), "--plan", "mig", "--worker", "127.0.0.1", "--out", str(out), "--run-id", "migtest",
            "--deadline-min", "40", "--export-reserve-min", "1", "--no-shutdown", "--anchor", "now", "--mig-ladder", "1,2", "--mig-rung-s", "6",
            "--mig-req-timeout-s", "20", "--mig-start-timeout-min", "2", "--mig-quality-conc", "8"]
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    summ = json.load(open(out / "migtest" / "_run" / "bench_summary.json"))
    arms = {x["id"]: x for x in summ["arms"]}
    checks = []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
    chk("bench exited 0", r.returncode == 0, f"rc={r.returncode} {r.stdout[-400:]} {r.stderr[-400:]}")
    chk("status completed", summ["status"] == "completed", summ.get("fatal"))
    chk("arms F_res, MIG_setup, M_res, M_off_224 recorded", {"F_res", "MIG_setup", "M_res", "M_off_224"} <= set(arms), list(arms))
    chk("MIG enabled before slices, created 2 devices", ("POST", "/lab/admin/mig", "enable") in S.calls and len(arms["MIG_setup"]["devices"]) == 2)
    f = arms["F_res"]
    chk("F_res ladder has 2 rungs with ttft/itl", len(f.get("ladder") or []) == 2 and all(x["ttft_p95"] is not None for x in f["ladder"]), f.get("ladder"))
    chk("F_res quality ran on r1", "r1" in (f.get("quality") or {}) and "short" in f["quality"]["r1"], f.get("quality"))
    chk("F_res memory summary has idle + load", (f.get("vram") or {}).get("load", {}).get("total_max_mib") is not None, f.get("vram"))
    mres = arms["M_res"]
    if a.scenario == "ok":
        chk("M_res two replicas, by_replica split in ladder", all(len((x.get("by_replica") or {})) == 2 for x in mres.get("ladder") or [{}]), mres.get("ladder"))
        chk("M_res fit verdict true", (mres.get("fit") or {}).get("fits") is True, mres.get("fit"))
    else:
        chk("M_res recorded as did_not_fit_or_start", mres.get("status") == "did_not_fit_or_start" and not mres["fit"]["fits"], mres.get("status"))
    moff = arms["M_off_224"]
    chk("M_off start checks parsed real coverage docs for r1 and r2", {"r1_start", "r2_start"} <= set((moff.get("checks") or {})), list((moff.get("checks") or {})))
    chk("M_off window phase totals for both replicas", set((moff.get("window") or {})) == {"r1", "r2"} and "phases" in moff["window"]["r1"]["phase"], list(moff.get("window") or {}))
    specs = moff.get("replicas") or []
    chk("M_off replicas started with cached mode + slots 224 + distinct MIG UUIDs",
        len(specs) == 2 and all(s["mode"] == "cached" and s["gpu_slots"] == 224 and s["device"].startswith("MIG-") for s in specs) and specs[0]["device"] != specs[1]["device"], specs)
    chk("F_res started on the whole GPU (device all)", [s["device"] for s in f.get("replicas") or []] == ["all"], f.get("replicas"))
    chk("runner wrote replica index per request", '"replica":1' in (out / "migtest" / "M_off_224" / "L_ladder" / "requests.jsonl").read_text())
    chk("telemetry sampled per-replica vLLM metrics", "p8002|" in (out / "migtest" / "M_off_224" / "L_ladder" / "telemetry.jsonl").read_text())
    for s in servers:
        s.shutdown()
    bad = [c for c in checks if not c[1]]
    for n, ok, d in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {n}" + ("" if ok else f"   {str(d)[:500]}"))
    print(f"\n{a.scenario}: {len(checks) - len(bad)}/{len(checks)} passed in {time.time() - t0:.0f}s; out {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
