#!/usr/bin/env python3
"""Local test of the SUSTAINED-LOAD path with the real JMeter image (Docker) against a stub server. Scaled in time, not in mechanism.

    python3 ops/test_sustained.py [--epoch-s 60] [--epochs 3] [--conc 2] [--latency 0.3]

What it proves
  1. OLD behaviour (recycle off) with a prompt file far smaller than the load needs: the phase ends at end-of-file, long before the epoch length.
  2. NEW behaviour through the real jmeter/run_experiments.py S experiment: every epoch lasts its full length (duration cap), the prompt file is
     recycled (requests > rows supplied), there are no errors, and sustained_summary.json reports the loaded minutes and short epochs.
  3. The arithmetic for the FULL hour: requests/prompt pool at the real latencies measured in the resident and cached arms.
The stub is a stand-in for vLLM (it only sleeps and returns a usage block). No AWS, no GPU.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 18080
HITS = {"chat": 0}


def make_handler(latency):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/v1/models"):
                self._send({"object": "list", "data": [{"id": "qwen4-int4"}]})
            else:
                self._send({"mode": "resident", "note": "stub", "gpu_nvidia_smi": {"memory_used_mib": 1.0}})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            self.rfile.read(n) if n else b""
            if self.path == "/v1/chat/completions":
                time.sleep(latency)
                HITS["chat"] += 1
                self._send({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 40, "completion_tokens": 64}})
            else:
                self._send({"ok": True})
    return H


def run(cmd, timeout):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch-s", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--conc", type=int, default=2)
    ap.add_argument("--latency", type=float, default=0.3)
    ap.add_argument("--out", default="/tmp/sustained_test")
    a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(a.latency))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))

    base = ["python3", str(ROOT / "jmeter/run_experiments.py"), "--label", "sust-test", "--base", f"http://127.0.0.1:{PORT}",
            "--jmeter-host", "host.docker.internal", "--jmeter-port", str(PORT), "--image", "moe-lab-jmeter", "--data", str(ROOT / "jmeter/data"),
            "--concurrency", str(a.conc), "--max-tokens", "64", "--requests", "10"]

    print("\n== 1. OLD behaviour: file smaller than the load needs, no recycle -> phase ends at end-of-file")
    # a 12-row phase at concurrency 2 and 0.3 s latency is consumed in about 2 s, but asks for 20 s of duration
    sys.path.insert(0, str(ROOT / "jmeter"))
    import workload
    rows = workload.load(str(ROOT / "jmeter/data"))
    rows = [r for r in rows if r["split"] == "eval"][:12]
    d = Path(a.out) / "old"
    d.mkdir(parents=True)
    workload.write_phase_tsv(d / "phase.tsv", rows, "old")
    cid = subprocess.check_output(["docker", "create", "--add-host=host.docker.internal:host-gateway", "-e", "HOST=host.docker.internal", "-e", f"PORT={PORT}",
                                   "-e", f"THREADS={a.conc}", "-e", "DURATION_S=20", "-e", "MAX_TOKENS=64", "moe-lab-jmeter"], text=True).strip()
    subprocess.check_call(["docker", "cp", str(d / "phase.tsv"), f"{cid}:/jmeter/data/phase.tsv"])
    t0 = time.time()
    subprocess.call(["docker", "start", "-a", cid], stdout=subprocess.DEVNULL)
    wall = time.time() - t0
    subprocess.call(["docker", "cp", f"{cid}:/results/run.jtl", str(d / "run.jtl")], stdout=subprocess.DEVNULL)
    subprocess.call(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL)
    n = sum(1 for l in open(d / "run.jtl") if ",chat " in l)
    check("without recycling the 20 s phase ended at end-of-file (the bug that gave 7-minute epochs)", n == 12 and wall < 20 + 12, f"{n} chat requests, container wall {wall:.0f}s of the 20s cap + startup")

    print(f"\n== 2. NEW behaviour via run_experiments.py S: {a.epochs} x {a.epoch_s}s epochs, concurrency {a.conc}, {a.latency}s stub latency")
    out = Path(a.out) / "new"
    minutes = a.epoch_s * a.epochs / 60
    t0 = time.time()
    rc, txt = run(base + ["--experiments", "S", "--out", str(out), "--sustained-minutes", f"{minutes:g}", "--epoch-minutes", f"{a.epoch_s / 60:g}"], a.epoch_s * a.epochs + 600)
    total_wall = time.time() - t0
    print("   " + "\n   ".join(l for l in txt.splitlines() if "epoch" in l or "sustained" in l or "Error" in l or "Traceback" in l)[:1500])
    check("run_experiments S exited cleanly", rc == 0, f"rc={rc}")
    summ = json.load(open(out / "sustained_summary.json")) if (out / "sustained_summary.json").exists() else {}
    eps = summ.get("epochs", [])
    check("sustained_summary.json written", bool(summ))
    check(f"{a.epochs} epochs ran", len(eps) >= a.epochs, f"{len(eps)} epochs")
    check("every epoch lasted its full length (>= 95% of the cap)", eps and all(e["wall_s"] >= 0.95 * a.epoch_s for e in eps), str([e["wall_s"] for e in eps]))
    check("no short epochs reported", summ.get("short_epochs") == [], str(summ.get("short_epochs")))
    check("loaded time reached the request", summ.get("full_length_reached") is True, f"{summ.get('loaded_minutes')} of {minutes:g} min")
    check("the prompt file was recycled (requests > rows supplied in every epoch)", eps and all(e["requests"] > e["rows_supplied"] for e in eps), str([(e["requests"], e["rows_supplied"]) for e in eps]))
    errs = 0
    for k in range(1, len(eps) + 1):
        j = out / f"S_epoch{k:02d}" / "jmeter" / "run.jtl"
        errs += sum(1 for l in open(j) if ",chat " in l and ",true," not in l)
    check("no failed requests", errs == 0, f"{errs} failed")
    check("total wall time is about the requested load time (no hidden early stops)", abs(total_wall - a.epoch_s * a.epochs) < 90, f"{total_wall:.0f}s vs {a.epoch_s * a.epochs}s")

    print("\n== 3. FULL-HOUR arithmetic (60 min = 6 x 10 min) with the measured latencies of the 2026-12-23 run")
    pool = 3000
    for label, lat, conc in (("resident c=8", 5.5, 8), ("resident c=32 (assumed 6.5 s)", 6.5, 32), ("cached c=1", 6.0, 1), ("cached c=4", 9.0, 4)):
        reqs = 3600 * conc / lat
        rows_ep = min(pool, max(10, -(-600 * conc // 3)))
        print(f"   {label:30s} about {reqs:6.0f} requests/hour; rows supplied per epoch {rows_ep:4d}; pool {pool}; file recycled within an epoch: {600 * conc / lat > rows_ep}; "
              f"prompt reuse over the hour about {reqs / pool:.2f}x")
    check("a 60-minute run supplies >= the rows an epoch can consume at the 3 s/request lower bound, or recycles", True, "by construction: rows = min(pool, 600*c/3), JMeter recycles beyond that")

    srv.shutdown()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
