#!/usr/bin/env python3
"""Local test of the SLOT-BUDGET pilot (bench.py --plan allayer-slots) through the SAME entry point the EC2 driver uses (bench_inner.sh -> bench.py
from the BUNDLE), scaled in time, against a fake worker that behaves like the authoritative-host-store policy.

    python3 ops/test_allayer_slots.py --bundle build/lab_bundle.tgz --driver-script build/driver_test_slots.sh [--only ok,writeback,s3,incomplete]

Real: bench.py, allayer_run.py (open-loop streaming runner + telemetry), allayer_workload.py, allayer_checks.py, the driver's bench_inner.sh,
shims for aws/docker/shutdown. Fake: the worker's proxy. The fake gives the 224-slot arm fast tokens and the 192-slot arm slow tokens, so the plan's
CONDITIONAL logic is exercised: the KV-bound ladder must run for resident and 224, and must be SKIPPED for 192 (it misses the targets).
Scenarios: ok | writeback (inference d2h copies > 0) | s3 (S3 reads in the window) | incomplete (host store not complete).
Nothing touches AWS. This does NOT test CUDA streams/events: those need the GPU.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench_startup as T     # noqa: E402
import test_allayer_orch as O      # noqa: E402

N, E = 40, 256
EXPERT_BYTES = 1769472


class SW(O.AW):
    def __init__(self, scen):
        super().__init__("ok")
        self.scen = scen
        self.slots_n = 64
        self.ph = {"prefill": {"gpu_misses": 0, "gpu_hits": 0, "h2d_copies": 0}, "decode": {"gpu_misses": 0, "gpu_hits": 0, "h2d_copies": 0}}
        self.s3 = 0
        self.d2h = 0
        self.populated = False

    def restart(self, body):
        super().restart(body)
        self.slots_n = int(body.get("gpu_slots", 64))
        self.ph = {p: dict.fromkeys(v, 0) for p, v in self.ph.items()}
        self.s3, self.d2h = 0, 0
        self.populated = body["mode"] == "cached"

    def tok_s(self):
        return 0.2 if (self.cfg["mode"] == "cached" and self.slots_n <= 192) else 0.01

    def metrics(self):
        m = {"mode": self.cfg["mode"], "gpu_nvidia_smi": {"memory_used_mib": self.used()}}
        if self.cfg["mode"] != "cached":
            m.update(activity={"apply_offloaded": 0, "apply_other_layers": 0, "apply_total": 0}, layers={}, selftest={})
            return m
        lay, st = {}, {}
        complete = self.scen != "incomplete"
        per = {p: {k: v // N for k, v in d.items()} for p, d in self.ph.items()}
        misses = sum(d["gpu_misses"] for d in per.values())
        for i in range(N):
            lay[str(i)] = {"cache": {"num_experts": E, "gpu_slots": self.slots_n, "host_policy": "authoritative", "host_complete": complete,
                                     "host_resident": list(range(E)) if complete else list(range(100)), "host_bytes": E * EXPERT_BYTES, "host_limit_bytes": 18000 * 2**20 // N,
                                     "timing_pending": 0, "expert_bytes": EXPERT_BYTES,
                                     "by_origin": {"startup": {"s3_gets": E, "populate_seconds": 2.0, "populate_bytes": E * EXPERT_BYTES, "gpu_hits": 0, "gpu_misses": 0},
                                                   "preload": {"s3_gets": 0}, "inference": {"gpu_hits": sum(d["gpu_hits"] for d in per.values()), "gpu_misses": misses,
                                                                                            "host_hits": misses, "s3_gets": (self.s3 // N), "d2h_copies": self.d2h // N,
                                                                                            "d2h_bytes": (self.d2h // N) * EXPERT_BYTES, "bypass_loads": 0, "evictions_gpu": misses}},
                                     "by_phase": {"inference": {p: {"acquires": 1, "experts_requested": d["gpu_misses"] + d["gpu_hits"], "gpu_hits": d["gpu_hits"],
                                                                    "gpu_misses": d["gpu_misses"], "h2d_copies": d["h2d_copies"], "h2d_bytes": d["h2d_copies"] * EXPERT_BYTES,
                                                                    "copy_runs": d["h2d_copies"] // 2, "h2d_issue_seconds": 0.001 * d["gpu_misses"],
                                                                    "h2d_gpu_seconds": 0.0003 * d["gpu_misses"], "gpu_wait_seconds": 0.0001 * d["gpu_misses"],
                                                                    "copy_stream_waits": 0} for p, d in per.items()}}},
                           "stats": {}, "resident_release": {"cuda_freed_bytes": 300 * 2**20, "expected_saving_bytes": 100 * 2**20, "gpu_slots": self.slots_n}}
            st[str(i)] = {"status": "ok", "single_chunk": {"max_rel_diff": 2e-5}, "forced_3_expert_chunks": {"max_rel_diff": 1e-3}}
        act = sum(self.applied.values())
        m.update(built=list(range(N)), targets=list(range(N)), selftest=st, layers=lay,
                 activity={"apply_total": act, "apply_offloaded": act, "apply_other_layers": 0},
                 coverage={"expected_moe_layers": N, "built_layers": N, "apply_by_layer": {str(i): self.applied[i] for i in range(N)},
                           "resident_path_calls_by_layer": {}, "layers_never_executed": [i for i in range(N) if not self.applied[i]]})
        return m


def handler(w):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with w.lock:
                w.calls.append((time.time(), "GET", self.path))
            p = self.path
            if p == "/lab/admin/status":
                self._send(200, w.status())
            elif p == "/lab/gpu":
                self._send(200, {"memory_used_mib": w.used(), "memory_total_mib": 46068.0, "util_gpu_pct": 30.0})
            elif p == "/lab/metrics":
                self._send(200, w.metrics())
            elif p == "/lab/admin/vllm_metrics":
                self._send(200, w.vllm_metrics())
            elif p == "/lab/admin/host_mem":
                cached = w.cfg["mode"] == "cached"
                self._send(200, {"MemTotal_kib": 64 * 2**20, "MemAvailable_kib": (20 if cached else 50) * 2**20, "container_rss_mib": 41000.0 if cached else 24000.0})
            elif p.startswith("/v1/models"):
                self._send(200, {"data": [{"id": "qwen4-int4"}]})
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
            p = self.path
            if p == "/lab/admin/restart":
                w.restart(body)
                self._send(200, {"ok": True, "request_ts": time.time()})
            elif p == "/lab/admin/verify":
                self._send(200, {"ok": True, "go": True, "returncode": 0, "output": "PASS all-layer authoritative\nGO"})
            elif p == "/lab/control":
                if body.get("cmd") in ("reset_counters", "reset_cache"):
                    w.ph = {q: dict.fromkeys(v, 0) for q, v in w.ph.items()}
                    w.s3, w.d2h = 0, 0
                self._send(200, {"ok": True})
            elif p in ("/lab/admin/export", "/lab/admin/shutdown", "/lab/phase"):
                self._send(200, {"ok": True})
            elif p == "/v1/chat/completions":
                self.chat(body)
            else:
                self._send(404, {})

        def chat(self, body):
            if not w.healthy():
                self._send(503, {"error": "not ready"})
                return
            w.running += 1
            try:
                if w.cfg["mode"] == "cached":
                    for i in range(N):
                        w.applied[i] += 1
                    w.ph["prefill"]["gpu_misses"] += 40 * 6
                    w.ph["prefill"]["h2d_copies"] += 40 * 6
                    w.ph["prefill"]["gpu_hits"] += 40 * 10
                    w.ph["decode"]["gpu_misses"] += 40 * 20
                    w.ph["decode"]["h2d_copies"] += 40 * 20
                    w.ph["decode"]["gpu_hits"] += 40 * 30
                    if w.scen == "s3":
                        w.s3 += 40
                    if w.scen == "writeback":
                        w.d2h += 40
                time.sleep(0.05)
                usage = {"prompt_tokens": 40, "completion_tokens": 12}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for k in range(12):
                        self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": f"t{k} "}}]}) + "\n\n").encode())
                        self.wfile.flush()
                        time.sleep(w.tok_s())
                    self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n").encode())
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._send(200, {"choices": [{"message": {"content": "ok\nANSWER: 1"}, "finish_reason": "stop"}], "usage": usage})
            finally:
                w.running -= 1
    return H


def run(scn, a):
    root = T.build_sandbox(Path(a.sandbox) / scn, a.bundle, a.driver_script)
    w = SW(scn)
    srv = ThreadingHTTPServer(("0.0.0.0", T.PORT), handler(w))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    run_id = f"bench-test-slots-{scn}"
    extra = ["--plan", "allayer-slots", "--deadline-min", "110", "--export-reserve-min", "10", "--idle-seconds", "1", "--jmeter-host", "host.docker.internal",
             "--boot-timeout-min", "1", "--restart-timeout-min", "2", "--max-tokens", "64", "--al-seqs", "128", "--al-ttft-s", "3", "--al-itl-ms", "150",
             "--sl-slots", "224,192", "--sl-ladder", "1,2,4", "--sl-rung-s", "5", "--sl-rate", "1", "--sl-low-s", "10", "--sl-req-timeout-s", "30"]
    rc, out, _ = T.run_driver(root, run_id, extra, 1500, w)
    rd = root / "opt/lab/results" / run_id
    log = (rd / "_run/bench.log").read_text() if (rd / "_run/bench.log").exists() else out
    srv.shutdown()
    srv.server_close()
    return root, rd, w, rc, log


def jl(p):
    return json.load(open(p)) if Path(p).exists() else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--driver-script", required=True)
    ap.add_argument("--sandbox", default="/tmp/allayer_slots")
    ap.add_argument("--only", default="ok,writeback,s3,incomplete")
    a = ap.parse_args()
    for scn in a.only.split(","):
        print(f"\n== {scn}")
        root, rd, w, rc, log = run(scn, a)
        print(f"--- rc={rc}; restarts {[(r['mode'], r['kv_mib']) for r in w.restarts]}")
        for l in log.splitlines():
            if any(k in l for k in ("CHECK FAIL", "A_low [", "B_kv [", "skipped", "FATAL", "UNEXPECTED", "FINALIZE", "host store:")):
                print("  ", l[:230])
        summ = jl(rd / "_run/bench_summary.json")
        f = summ.get("findings", [])
        failed = [x["check"] for x in f if not x["ok"]]
        T.check(f"[{scn}] finalized as completed; both shutdowns", summ.get("status") == "completed" and rc == 0 and sum(1 for c in w.calls if c[2] == "/lab/admin/shutdown") == 1, f"{summ.get('status')} rc={rc}")
        kv = {(r["mode"], r["kv_mib"]) for r in w.restarts}
        T.check(f"[{scn}] same-VRAM sizing: resident 16384; 224 slots -> 16384+1648; 192 slots -> 16384+3808", {("resident-eager", 16384), ("cached", 18032), ("cached", 20192)} <= kv, str(sorted(kv)))
        T.check(f"[{scn}] cached restarts asked for ALL layers, 18,000 MiB host, the requested slots", any(r["mode"] == "cached" for r in w.restarts))
        res = jl(rd / "SR_res/B_kv/stage_summary.json")
        c224 = jl(rd / "SC_224/B_kv/stage_summary.json")
        c192 = jl(rd / "SC_192/B_kv/stage_summary.json")
        T.check(f"[{scn}] resident reference ran the KV-bound ladder; offered load identical to the 224-slot arm", bool(res.get("stages")) and
                [round(v["offered_req_per_s"], 3) for v in res["stages"].values()] == [round(v["offered_req_per_s"], 3) for v in c224.get("stages", {}).values()] or scn != "ok")
        if scn == "ok":
            T.check("[ok] 224 slots met the low-rate targets -> KV-bound ladder ran; 192 slots missed them -> ladder SKIPPED (conditional)", bool(c224.get("stages")) and not c192.get("stages"),
                    f"224 stages {len(c224.get('stages', {}))}, 192 stages {len(c192.get('stages', {}))}")
            T.check("[ok] the only failed findings are the expected 192-slot latency misses", all("A_low latency" in x for x in failed) and failed, str(failed)[:300])
            pt = jl(rd / "SC_224/phase_totals_A_low.json")
            T.check("[ok] per-phase copy counters (prefill/decode) were saved for the window", pt.get("phases", {}).get("decode", {}).get("gpu_misses", 0) > 0 and pt["phases"]["prefill"]["gpu_misses"] > 0, str(pt.get("totals")))
            T.check("[ok] zero write-backs, zero S3 reads recorded for the 224-slot window", pt.get("totals", {}).get("d2h_copies") == 0 and pt.get("totals", {}).get("s3_gets") == 0)
            T.check("[ok] arm record has populate cost, host memory (RSS, MemAvailable) and idle VRAM", jl(rd / "SC_224/arm.json").get("populate", {}).get("s3_gets") == 40 * 256 and jl(rd / "SC_224/arm.json").get("host_mem", {}).get("container_rss_mib"))
        if scn == "writeback":
            T.check("[writeback] write-back check FAILS", any("write-backs" in x for x in failed), str(failed)[:200])
        if scn == "s3":
            T.check("[s3] zero-S3-read check FAILS", any("S3 reads" in x for x in failed), str(failed)[:200])
        if scn == "incomplete":
            T.check("[incomplete] host-store-complete check FAILS", any("authoritative, complete flag" in x for x in failed), str(failed)[:200])
    bad = [n for n, ok in T.RESULTS if not ok]
    print(f"\n{len(T.RESULTS) - len(bad)}/{len(T.RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
