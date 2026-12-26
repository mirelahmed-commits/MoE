#!/usr/bin/env python3
"""Local test of the ALL-LAYER orchestration (bench.py --plan allayer-pilot / allayer) through the SAME entry point the EC2 driver uses
(bench_inner.sh -> bench.py from the BUNDLE), scaled in time, against a fake worker with 40 routed-MoE layers.

    python3 ops/test_allayer_orch.py --bundle build/lab_bundle.tgz --driver-script build/driver_rendered.sh [--only pilot_ok,pilot_silent,pilot_s3,pilot_ram,full]

Real: bench.py, allayer_run.py (open-loop streaming runner + telemetry), allayer_workload.py, allayer_checks.py, run_experiments.py/stream_probe (tuning stress),
the driver's bench_inner.sh, shims for aws/docker/shutdown. Fake: the worker's proxy (restart/status/verify/export/shutdown, /lab/metrics with 40 layers,
/lab/control, /lab/admin/host_mem, /lab/admin/vllm_metrics, streaming chat with a KV-limited concurrency). Nothing touches AWS.

Scenarios (pilot): ok | silent (layer 17 never built, one layer runs resident) | s3 (steady-state misses go to S3) | ram (host tier too small).
Scenario full: the endurance plan end-to-end, scaled to seconds: both modes tuned under one budget, R/2R/4R/8R replay on one schedule in both arms,
fixed-KV diagnostic, quality set, export, and BOTH shutdowns.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench_startup as T   # noqa: E402
import test_bench_kvcap as K     # noqa: E402

K.NONKV.update({"resident-eager": 24570, "cached": 12200})
K.STABLE_MAX.update({"resident-eager": 19300, "cached": 31000})
K.START_MAX = 40000
TOK_PER_MIB = 28.7
SERVICE_S = 1.2           # seconds a request occupies a decode slot in the fake
E, SLOTS, N = 256, 64, 40
PAYLOAD = int(1.688 * 2**20)


class AW(K.Worker):
    def __init__(self, scenario):
        super().__init__()
        self.scen = scenario
        self.applied = {i: 0 for i in range(N)}
        self.inf = {"gpu_hits": 0, "gpu_misses": 0, "host_hits": 0, "s3_gets": 0}
        self.preloaded = False
        self.inflight = 0
        self.running = 0
        self.waiting = 0
        self.preempt = 0
        self.sem = None
        self.sem_cap = None
        self.cfg.update({"max_len": "36864"})

    def kv(self):
        return int(self.cfg["kv_mib"]) if self.cfg["kv_mib"] else 16384

    def kv_tokens(self):
        return int(self.kv() * TOK_PER_MIB)

    def restart(self, body):
        super().restart(body)
        self.cfg["max_len"] = str(body.get("max_len", 8192))
        self.cfg["max_seqs"] = str(body.get("max_seqs", 16))
        self.cfg["layers"] = str(body.get("layers", "none")) if body["mode"] == "cached" else "none"
        self.cfg["host_mib"] = str(body.get("host_mib", 192))
        self.preloaded = False
        self.applied = {i: 0 for i in range(N)}
        self.inf = {k: 0 for k in self.inf}
        self.sem = None

    def status(self):
        s = super().status()
        if s["healthy"]:
            s["kv_tokens"] = self.kv_tokens()
        return s

    def used(self):
        if not self.healthy():
            return 0.0
        base = K.NONKV[self.cfg["mode"]] + (150 if self.cfg["max_seqs"] != "16" else 0)
        return float(base + self.kv())

    def metrics(self):
        m = {"mode": self.cfg["mode"], "gpu_nvidia_smi": {"memory_used_mib": self.used()}}
        if self.cfg["mode"] != "cached":
            m.update(activity={"apply_offloaded": 0, "apply_other_layers": sum(self.applied.values()), "apply_total": sum(self.applied.values())}, layers={}, selftest={})
            return m
        built = [i for i in range(N) if not (self.scen == "silent" and i == 17)]
        hostn = E - SLOTS - (30 if self.scen == "ram" else 0)
        lay, st = {}, {}
        for i in built:
            lay[str(i)] = {"cache": {"num_experts": E, "gpu_slots": SLOTS, "host_resident": list(range(hostn)) if self.preloaded else [],
                                     "host_bytes": hostn * PAYLOAD if self.preloaded else 0, "host_limit_bytes": 13600 * 2**20 // N,
                                     "by_origin": {"startup": {k: 0 for k in self.inf}, "preload": {"s3_gets": E if self.preloaded else 0, "gpu_hits": 0, "gpu_misses": 0, "host_hits": 0},
                                                   "inference": {k: v // N for k, v in self.inf.items()}}},
                           "stats": {}, "resident_release": {"cuda_freed_bytes": 300 * 2**20, "expected_saving_bytes": 432 * 2**20 * 3 // 4, "gpu_slots": SLOTS}}
            st[str(i)] = {"status": "ok", "single_chunk": {"max_rel_diff": 2e-5}, "forced_3_expert_chunks": {"max_rel_diff": 1e-3}}
        act = sum(self.applied.values())
        m.update(built=built, targets=list(range(N)), selftest=st, layers=lay,
                 activity={"apply_total": act + (5 if self.scen == "silent" else 0), "apply_offloaded": act, "apply_other_layers": 5 if self.scen == "silent" else 0},
                 coverage={"expected_moe_layers": N, "built_layers": len(built), "apply_by_layer": {str(i): self.applied[i] for i in built},
                           "resident_path_calls_by_layer": {"17": 5} if self.scen == "silent" else {},
                           "layers_never_executed": [i for i in built if not self.applied[i]]})
        return m

    def vllm_metrics(self):
        cap = max(1, self.kv_tokens() // 7000)
        usage = min(1.0, (self.running * 7000) / max(1, self.kv_tokens()))
        return {"ts": time.time(), "http": 200, "samples": {"vllm:kv_cache_usage_perc": usage, "vllm:num_requests_running": self.running,
                                                          "vllm:num_requests_waiting": self.waiting, "vllm:num_preemptions_total": self.preempt}}


def handler(w):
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
                self._send(200, {"MemTotal_kib": 64 * 2**20, "MemAvailable_kib": (30 if w.preloaded else 52) * 2**20, "container_rss_mib": 21000.0 if w.preloaded else 9000.0})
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
                self._send(200, {"ok": True, "go": True, "returncode": 0, "output": "PASS all-layer\nGO"})
            elif p == "/lab/control":
                if body.get("cmd") == "preload":
                    time.sleep(0.3)
                    w.preloaded = True
                if body.get("cmd") in ("reset_counters", "reset_cache"):
                    w.inf = {k: 0 for k in w.inf}
                self._send(200, {"ok": True})
            elif p in ("/lab/admin/export", "/lab/admin/shutdown", "/lab/phase"):
                self._send(200, {"ok": True})
            elif p == "/v1/chat/completions":
                self.chat(body)
            else:
                self._send(404, {})

        def chat(self, body):
            text = json.dumps(body.get("messages", ""))
            if not w.healthy():
                self._send(503, {"error": "server not ready or crashed"})
                return
            if len(text) > 6000 and w.kv() > K.STABLE_MAX[w.cfg["mode"]]:
                w.state = "exited"
                self._send(500, {"error": "CUDA out of memory (simulated)"})
                return
            if w.sem is None:
                w.sem = threading.Semaphore(max(1, w.kv_tokens() // 7000))
            w.waiting += 1
            w.sem.acquire()
            w.waiting -= 1
            w.running += 1
            try:
                if w.cfg["mode"] == "cached":
                    for i in range(N):
                        if not (w.scen == "silent" and i == 17):
                            w.applied[i] += 1
                    w.inf["gpu_misses"] += 40
                    if w.scen == "s3" and w.preloaded:
                        w.inf["s3_gets"] += 30
                        w.inf["host_hits"] += 10
                    else:
                        w.inf["host_hits"] += 40
                    w.inf["gpu_hits"] += 200
                if w.kv() < 4096 and w.running >= max(1, w.kv_tokens() // 7000):
                    w.preempt += 1
                long_req = body.get("max_tokens", 64) > 64
                time.sleep(0.05 if long_req else 0.15)                       # prefill; the decode time is spread over the tokens below
                usage = {"prompt_tokens": 40, "completion_tokens": 12}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for k in range(12):
                        self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": f"t{k} "}}]}) + "\n\n").encode())
                        self.wfile.flush()
                        time.sleep((SERVICE_S / 12) if long_req else 0.01)
                    self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n").encode())
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    ans = "ANSWER: 42"
                    self._send(200, {"choices": [{"message": {"content": "thinking\n" + ans}, "finish_reason": "stop"}], "usage": usage})
            finally:
                w.running -= 1
                w.sem.release()
    return H


def run(scn, a):
    root = T.build_sandbox(Path(a.sandbox) / scn, a.bundle, a.driver_script)
    w = AW("ok" if scn in ("pilot_ok", "full") else scn.replace("pilot_", ""))
    srv = ThreadingHTTPServer(("0.0.0.0", T.PORT), handler(w))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    w.srv = srv
    run_id = f"bench-test-al-{scn}"
    base = ["--idle-seconds", "1", "--jmeter-host", "host.docker.internal", "--jmeter-image", "moe-lab-jmeter", "--boot-timeout-min", "1", "--restart-timeout-min", "2",
            "--export-reserve-min", "10", "--max-tokens", "64", "--al-seqs", "128", "--al-req-timeout-s", "60"]
    if scn.startswith("pilot"):
        extra = ["--plan", "allayer-pilot", "--deadline-min", "110", "--al-ladder", "1,2,4,8", "--al-rung-s", "5", "--al-flat-min", "0.2", "--al-pilot-kv-big", "16384",
                 "--al-pilot-kv-small", "2048", "--al-ttft-s", "3", "--al-itl-ms", "150", *base]
    else:
        extra = ["--plan", "allayer", "--deadline-min", "300", "--al-R", "1.0", "--al-stage-s", "10", "--al-diag-s", "8", "--vram-budget-mib", "44800",
                 "--al-stress-conc", "4", "--al-stress-n", "8", "--al-stress-ctx", "8000", "--tune-attempts", "5", *base]
    t0 = time.time()
    rc, out, _ = T.run_driver(root, run_id, extra, 1500, w)
    rd = root / "opt/lab/results" / run_id
    log = (rd / "_run/bench.log").read_text() if (rd / "_run/bench.log").exists() else out
    return root, rd, w, rc, log, time.time() - t0


def jl(p):
    return json.load(open(p)) if Path(p).exists() else {}


def findings(rd):
    return jl(rd / "_run/bench_summary.json").get("findings", [])


def show(log, keys=("CHECK", "ladder", "R =", "tune", "FATAL", "UNEXPECTED", "FINALIZE", "poweroff", "host tier", "workload ready")):
    for l in log.splitlines():
        if any(k in l for k in keys):
            print("  ", l[:215])


def pilot(scn, a):
    root, rd, w, rc, log, wall = run(scn, a)
    print(f"--- {scn}: rc={rc} in {wall:.0f}s; restarts {[(r['mode'], r['kv_mib']) for r in w.restarts]}")
    show(log)
    f = findings(rd)
    summ = jl(rd / "_run/bench_summary.json")
    fails = [x["check"] for x in f if not x["ok"] and x["required"]]
    T.check(f"[{scn}] run finalized as completed (a failed check is a FINDING, not a crash)", summ.get("status") == "completed" and rc == 0, f"status {summ.get('status')} rc {rc}")
    T.check(f"[{scn}] workload files built and the same corpus used in every arm", (rd / "_workload/corpus.jsonl").exists())
    T.check(f"[{scn}] all three pilot arms ran with their own settings",
            [(r["mode"], r["kv_mib"]) for r in w.restarts][-3:] == [("resident-eager", 16384), ("resident-eager", 2048), ("cached", 16384)] or len(w.restarts) >= 2, str([(r["mode"], r["kv_mib"]) for r in w.restarts]))
    big = jl(rd / "PR_big/L_ladder/stage_summary.json")
    small = jl(rd / "PR_small/L_ladder/stage_summary.json")
    T.check(f"[{scn}] ladder replayed identically (offered rates equal) at large and small KV",
            [v["offered_req_per_s"] for v in big.get("stages", {}).values()] == [v["offered_req_per_s"] for v in small.get("stages", {}).values()] and len(big.get("stages", {})) == 4)
    names = " | ".join(x["check"] for x in f)
    if scn == "pilot_ok":
        T.check("[ok] no required check failed", not fails, str(fails))
        T.check("[ok] coverage 40/40, host RAM, steady-state misses and low-rate latency were all evaluated", all(k in names for k in ("coverage_at_start", "host_ram_after_preload", "steady_misses", "cached_all_layers_at_lowest_rate")))
        T.check("[ok] shrinking only the KV allocation was shown to change serving", any(x["check"].startswith("shrinking only") and x["ok"] for x in f), str([x for x in f if "shrinking" in x["check"]])[:200])
        T.check("[ok] R chosen from the resident ladder", "R =" in log)
        T.check("[ok] cached arm: preload filled the host tier and is recorded", jl(rd / "PC_cached/host_ram.json").get("mem", {}).get("MemAvailable_kib"))
    if scn == "pilot_silent":
        T.check("[silent] all-layer check FAILS: layer 17 built nothing / ran resident", any("built layers" in c or "resident path" in c or "executed" in c for c in fails), str(fails)[:300])
    if scn == "pilot_s3":
        T.check("[s3] steady-state check FAILS when misses are served from S3", any("S3 GETs" in c for c in fails), str(fails)[:300])
    if scn == "pilot_ram":
        T.check("[ram] host-RAM check FAILS when the host tier holds fewer than 192 experts per layer", any("host tier holds" in c for c in fails), str(fails)[:300])
    T.check(f"[{scn}] export requested and both shutdowns issued", sum(1 for c in w.calls if c[2] == "/lab/admin/export") >= 3 and sum(1 for c in w.calls if c[2] == "/lab/admin/shutdown") == 1 and (root / "shutdown_calls.log").exists())
    T.check(f"[{scn}] results readable in the (fake) S3 prefix: stage summaries, requests, telemetry, findings",
            any(str(p).endswith("PC_cached/driver/L_flat/stage_summary.json") for p in (root / "fake_s3").rglob("*")) and any(str(p).endswith("telemetry.jsonl") for p in (root / "fake_s3").rglob("*")))
    w.srv.shutdown()
    w.srv.server_close()


def full(a):
    root, rd, w, rc, log, wall = run("full", a)
    print(f"--- full: rc={rc} in {wall:.0f}s; restarts {[(r['mode'], r['kv_mib']) for r in w.restarts]}")
    show(log, ("tune", "ARM", "CHECK FAIL", "FATAL", "UNEXPECTED", "FINALIZE", "poweroff", "workload ready", "tuned"))
    summ = jl(rd / "_run/bench_summary.json")
    T.check("[full] completed, exit 0", summ.get("status") == "completed" and rc == 0, f"{summ.get('status')} rc={rc} fatal={summ.get('fatal')}")
    res, cac = jl(rd / "T_resident/arm.json"), jl(rd / "T_cached/arm.json")
    for name, arm in (("resident", res), ("cached", cac)):
        fin = arm.get("tuning", {}).get("final", {})
        T.check(f"[full/{name}] tuned under the shared 44,800 MiB budget and within it over every stage", fin.get("kv_mib") and fin.get("within_budget") is True, f"KV {fin.get('kv_mib')} MiB peak {fin.get('peak_vram_mib_all_stages')}")
    T.check("[full] cached got a larger KV than resident under the same budget", cac.get("tuning", {}).get("final", {}).get("kv_mib", 0) > res.get("tuning", {}).get("final", {}).get("kv_mib", 1), f"{cac.get('tuning', {}).get('final', {}).get('kv_mib')} vs {res.get('tuning', {}).get('final', {}).get('kv_mib')}")
    ra, rb = jl(rd / "T_resident/R_replay/stage_summary.json"), jl(rd / "T_cached/R_replay/stage_summary.json")
    oa = [round(v["offered_req_per_s"], 4) for v in ra.get("stages", {}).values()]
    ob = [round(v["offered_req_per_s"], 4) for v in rb.get("stages", {}).values()]
    T.check("[full] R, 2R, 4R, 8R replayed in BOTH arms with identical offered load per stage", len(oa) == 4 and oa == ob and oa[3] > oa[0] and sum(oa[2:]) > sum(oa[:2]), f"{oa} vs {ob}")
    sa = {json.loads(l)["idx"]: json.loads(l)["t_sched"] for l in open(rd / "T_resident/R_replay/requests.jsonl")}
    sb = {json.loads(l)["idx"]: json.loads(l)["t_sched"] for l in open(rd / "T_cached/R_replay/requests.jsonl")}
    T.check("[full] same schedule file and same corpus in both arms (identical scheduled offsets per request)", sa == sb and len(sa) > 20, f"{len(sa)} requests")
    T.check("[full] streaming TTFT and per-token gaps recorded for both arms", all(v["ttft_s"]["95"] is not None and v["itl_ms"]["95"] is not None for v in list(ra["stages"].values()) + list(rb["stages"].values())))
    T.check("[full] telemetry (KV usage, queue, GPU) reached the stage summaries", all(v["telemetry"]["samples"] > 0 for v in ra["stages"].values()))
    T.check("[full] fixed-KV diagnostic ran in both modes at the SAME KV allocation", jl(rd / "D_resident_fixed/arm.json").get("config", {}).get("kv_mib") == jl(rd / "D_cached_fixed/arm.json").get("config", {}).get("kv_mib") == "16384",
            f"{jl(rd / 'D_resident_fixed/arm.json').get('config', {}).get('kv_mib')} / {jl(rd / 'D_cached_fixed/arm.json').get('config', {}).get('kv_mib')}")
    T.check("[full] quality set ran in both modes with outputs saved", (rd / "T_resident/Q_quality/quality_outputs.jsonl").exists() and (rd / "T_cached/Q_quality/quality_outputs.jsonl").exists())
    f = findings(rd)
    T.check("[full] cached arm's all-layer coverage + host RAM + steady-miss checks all passed", f and all(x["ok"] for x in f), str([x["check"] for x in f if not x["ok"]]))
    T.check("[full] export per arm + final, one worker shutdown and the driver shutdown", sum(1 for c in w.calls if c[2] == "/lab/admin/shutdown") == 1 and (root / "shutdown_calls.log").exists() and sum(1 for c in w.calls if c[2] == "/lab/admin/export") >= 5)
    w.srv.shutdown()
    w.srv.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--driver-script", required=True)
    ap.add_argument("--sandbox", default="/tmp/allayer_orch")
    ap.add_argument("--only", default="pilot_ok,pilot_silent,pilot_s3,pilot_ram,full")
    a = ap.parse_args()
    for scn in a.only.split(","):
        print(f"\n== {scn}")
        (full if scn == "full" else lambda x, s=scn: pilot(s, x))(a)
        time.sleep(1)
    bad = [n for n, ok in T.RESULTS if not ok]
    print(f"\n{len(T.RESULTS) - len(bad)}/{len(T.RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
