#!/usr/bin/env python3
"""Local proof for the open-loop streaming runner (jmeter/allayer_run.py). Real: the runner, its raw-socket SSE client, the schedule files.
Fake: an asyncio HTTP server that streams chunked SSE with controllable speed and answers the worker's /lab/* telemetry routes.

    python3 ops/test_allayer_runner.py

Checks: R -> 2R -> 4R -> 8R arrivals on one clock for BOTH arms (same schedule file -> same offsets, sends within a few ms); TTFT and per-token gaps recorded;
a slow server does NOT reduce offered load (open loop: sends stay on schedule while in-flight grows); a hung request ends as a recorded timeout;
SIGTERM mid-run still writes requests + summaries; telemetry (KV usage, waiting, preemptions, GPU) lands in each stage summary.
"""
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jmeter"))
import allayer_workload as AW   # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


class Fake:
    """Worker stand-in. speed: seconds per token; first_s: prefill delay; capacity: concurrent decoders (others wait = queueing); hang_ids never answer."""

    def __init__(self, first_s=0.05, tok_s=0.01, capacity=1000, ntok=12, hang=()):
        self.first_s, self.tok_s, self.capacity, self.ntok, self.hang = first_s, tok_s, capacity, ntok, set(hang)
        self.running = self.waiting = 0
        self.preempt = 0
        self.sem = None
        self.seen = []

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            line = head.split(b"\r\n")[0].decode()
            hdr = {l.split(b":")[0].lower().decode(): l.split(b":", 1)[1].strip().decode() for l in head.split(b"\r\n")[1:] if b":" in l}
            body = await reader.readexactly(int(hdr.get("content-length", 0))) if hdr.get("content-length") else b""
            path = line.split()[1]
            if path == "/lab/admin/vllm_metrics":
                kv = min(1.0, self.running / 20)
                j = {"ts": time.time(), "samples": {"vllm:kv_cache_usage_perc": kv, "vllm:num_requests_running": self.running,
                                                    "vllm:num_requests_waiting": self.waiting, "vllm:num_preemptions_total": self.preempt}}
                return await self.json(writer, j)
            if path == "/lab/gpu":
                return await self.json(writer, {"memory_used_mib": 40000 + self.running, "util_gpu_pct": 50})
            if path == "/lab/metrics":
                return await self.json(writer, {"activity": {"apply_total": 1}, "coverage": {"built_layers": 40}, "layers": {}})
            req = json.loads(body)
            self.seen.append(time.time())
            prompt = req["messages"][0]["content"]
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")

            def chunk(d):
                b = ("data: " + d + "\n\n").encode()
                writer.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            if self.sem is None:
                self.sem = asyncio.Semaphore(self.capacity)
            self.waiting += 1
            async with self.sem:
                self.waiting -= 1
                self.running += 1
                try:
                    if any(h in prompt for h in self.hang):
                        await asyncio.sleep(3600)
                    await asyncio.sleep(self.first_s)
                    for i in range(min(self.ntok, req["max_tokens"])):
                        chunk(json.dumps({"choices": [{"delta": {"content": f"t{i} "}}]}))
                        await writer.drain()
                        await asyncio.sleep(self.tok_s)
                    chunk(json.dumps({"choices": [], "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": self.ntok}}))
                    chunk("[DONE]")
                    writer.write(b"0\r\n\r\n")
                    await writer.drain()
                finally:
                    self.running -= 1
        except Exception:                                                           # noqa: BLE001
            pass
        finally:
            try:
                writer.close()
            except Exception:                                                       # noqa: BLE001
                pass

    async def json(self, writer, j):
        b = json.dumps(j).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
        await writer.drain()


def serve(fake):
    loop = asyncio.new_event_loop()
    started = threading.Event()
    box = {}

    def run():
        asyncio.set_event_loop(loop)
        srv = loop.run_until_complete(asyncio.start_server(fake.handle, "127.0.0.1", 0))
        box["port"], box["srv"] = srv.sockets[0].getsockname()[1], srv
        started.set()
        loop.run_forever()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    started.wait(5)
    return box["port"], lambda: loop.call_soon_threadsafe(loop.stop)


def make_inputs(tmp, R, stage_s, seed=7):
    rates = [R * m for m in (1, 2, 4, 8)]
    sched = AW.arrival_times(rates, stage_s, random.Random(seed))
    rows = []
    with open(tmp / "corpus.jsonl", "w") as fc, open(tmp / "schedule.tsv", "w") as fs:
        for i, (t, si) in enumerate(sched):
            row = {"id": f"chat-{i:06d}", "cls": "chat", "prompt": f"question {i} " + ("HANG " if i == 3 and tmp.name == "hang" else ""), "max_tokens": 16, "in_tokens_est": 50}
            rows.append(row)
            fc.write(json.dumps(row) + "\n")
            fs.write(f"{i}\t{t}\t{si}\t{row['id']}\n")
    return sched


def run_arm(tmp, port, name, stage_s, extra=(), sig_after=None):
    out = tmp / name
    argv = [sys.executable, str(HERE.parent / "jmeter/allayer_run.py"), "replay", "--base", f"http://127.0.0.1:{port}", "--corpus", str(tmp / "corpus.jsonl"),
            "--schedule", str(tmp / "schedule.tsv"), "--stage-s", str(stage_s), "--out", str(out), "--save-text-every", "5", *extra]
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if sig_after:
        time.sleep(sig_after)
        p.send_signal(signal.SIGTERM)
    o, _ = p.communicate(timeout=120)
    return out, p.returncode, o


def load(out):
    return [json.loads(l) for l in open(out / "requests.jsonl")]


def main():
    base = Path(tempfile.mkdtemp(prefix="allayer_test_"))
    stage_s, R = 3.0, 2.0                       # 2, 4, 8, 16 req/s for 3 s each: 6, 12, 24, 48 expected arrivals
    print("\n== A: both arms replay one schedule (fast server vs slow server with 4 decode slots)")
    tmp = base / "same"
    tmp.mkdir()
    sched = make_inputs(tmp, R, stage_s)
    per_stage = [sum(1 for _, s in sched if s == i) for i in range(4)]
    check("schedule has R, 2R, 4R, 8R arrivals (ratios within sampling noise)", per_stage[3] > per_stage[2] > per_stage[0] and per_stage[3] > 2 * per_stage[1] and per_stage[2] > per_stage[1], str(per_stage))
    fast, slow = Fake(first_s=0.02, tok_s=0.005), Fake(first_s=0.4, tok_s=0.08, capacity=4)
    pf, stop_f = serve(fast)
    ps, stop_s = serve(slow)
    of, rcf, logf = run_arm(tmp, pf, "arm_fast", stage_s)
    os_, rcs, logs = run_arm(tmp, ps, "arm_slow", stage_s)
    a, b = load(of), load(os_)
    check("both runs exit 0", rcf == 0 and rcs == 0, f"rc {rcf}/{rcs}")
    check("every scheduled arrival produced exactly one record in both arms", len(a) == len(b) == len(sched), f"{len(a)} / {len(b)} / {len(sched)}")
    sa = {r["idx"]: r["t_sched"] for r in a}
    sb = {r["idx"]: r["t_sched"] for r in b}
    check("identical scheduled offsets in both arms (same clock, same file)", sa == sb)
    late_a = max(r["lateness_ms"] for r in a)
    late_b = max(r["lateness_ms"] for r in b)
    check("actual send times track the schedule in the FAST arm (max lateness < 100 ms)", late_a < 100, f"{late_a:.1f} ms")
    check("... and in the SLOW arm: the slow server did not delay arrivals (open loop)", late_b < 100, f"{late_b:.1f} ms")
    sl = json.load(open(os_ / "stage_summary.json"))
    fa = json.load(open(of / "stage_summary.json"))
    check("slow server: offered req/s per stage identical to the fast arm", [sl["stages"][str(i)]["offered_req_per_s"] for i in range(4)] == [fa["stages"][str(i)]["offered_req_per_s"] for i in range(4)])
    check("slow server: in-flight count grew well beyond its 4 decode slots (queueing, not throttled load)", sl["peak_in_flight"] > 8, f"peak {sl['peak_in_flight']} vs fast {fa['peak_in_flight']}")
    check("slow server: p95 TTFT much larger than the fast arm's", sl["stages"]["3"]["ttft_s"]["95"] > 5 * fa["stages"]["3"]["ttft_s"]["95"], f"{sl['stages']['3']['ttft_s']['95']:.2f}s vs {fa['stages']['3']['ttft_s']['95']:.3f}s")
    ok_a = [r for r in a if r["ok"]]
    check("TTFT recorded for every ok request", all(r["ttft_s"] is not None and r["ttft_s"] > 0 for r in ok_a), f"{len(ok_a)} ok")
    check("per-token gaps recorded (chunks-1 gaps per request) and near the server's 5 ms pace", all(len(r["itl_ms"]) == r["chunks"] - 1 and r["chunks"] == 12 for r in ok_a) and 3 < fa["stages"]["0"]["itl_ms"]["50"] < 40, f"p50 {fa['stages']['0']['itl_ms']['50']:.1f} ms")
    check("decode time = e2e - ttft recorded; usage tokens captured", all(r["decode_s"] is not None and r["completion_tokens"] == 12 for r in ok_a))
    check("every 5th request kept its generated text", all(("text" in r) == (r["idx"] % 5 == 0) for r in a))
    t = sl["stages"]["3"]["telemetry"]
    check("driver-side telemetry reached the stage summary (KV usage, running, waiting, GPU MiB)", t["samples"] > 0 and t["kv_usage_max"] is not None and t["waiting_max"] is not None and t["gpu_mib_max"] is not None, str(t))
    check("slow arm's telemetry saw queueing (waiting > 0) while fast arm's did not", (t["waiting_max"] or 0) > 0 and (fa["stages"]["3"]["telemetry"]["waiting_max"] or 0) <= 1)
    tl = (os_ / "telemetry.jsonl").read_text().splitlines()
    check("telemetry written about once a second", len(tl) >= 8, f"{len(tl)} lines in {sl['wall_s']} s")
    stop_f(), stop_s()

    print("\n== B: a hung request becomes a recorded timeout; the rest of the load is unaffected")
    tmp = base / "hang"
    tmp.mkdir()
    make_inputs(tmp, R, stage_s)
    hs = Fake(hang=("HANG",))
    ph, stop_h = serve(hs)
    oh, rc, log = run_arm(tmp, ph, "arm", stage_s, extra=("--request-timeout-s", "2"))
    h = load(oh)
    to = [r for r in h if r.get("timeout")]
    check("exactly the hung request timed out and was recorded as a failure", len(to) == 1 and not to[0]["ok"] and "timeout" in to[0]["err"], f"{len(to)} timeouts")
    check("all other requests succeeded and arrivals stayed on schedule", sum(r["ok"] for r in h) == len(h) - 1 and max(r["lateness_ms"] for r in h) < 100)
    check("timeout counted in the stage summary", sum(s["timeouts"] for s in json.load(open(oh / "stage_summary.json"))["stages"].values()) == 1)
    stop_h()

    print("\n== C: SIGTERM mid-run (e.g. the benchmark deadline) still writes the records and summaries")
    tmp = base / "term"
    tmp.mkdir()
    make_inputs(tmp, R, stage_s)
    ts = Fake()
    pt, stop_t = serve(ts)
    ot, rc, log = run_arm(tmp, pt, "arm", stage_s, sig_after=4.5)
    tr = load(ot)
    sm = json.load(open(ot / "stage_summary.json"))
    check("runner exited cleanly after SIGTERM", rc == 0, f"rc {rc}")
    check("requests sent before the signal were recorded; unsent ones counted, not hidden", len(tr) > 0 and sm["stopped_by_signal"] and sm["never_sent_due_to_stop"] > 0 and sm["sent_but_unrecorded"] <= 2 and len(tr) + sm["never_sent_due_to_stop"] + sm["sent_but_unrecorded"] == sm["arrivals_scheduled"], f"{len(tr)} recorded + {sm['never_sent_due_to_stop']} never sent + {sm['sent_but_unrecorded']} cancelled before start = {sm['arrivals_scheduled']}")
    check("stage_summary.json exists after the signal", (ot / "stage_summary.json").exists())
    stop_t()

    print("\n== D: re-summarising from requests.jsonl alone reproduces the stage summary")
    r = subprocess.run([sys.executable, str(HERE.parent / "jmeter/allayer_run.py"), "summarize", "--out", str(os_), "--stage-s", str(stage_s)], capture_output=True, text=True)
    again = json.loads(r.stdout)
    check("summarize == replay's own summary (stage 3 ok / p95 ttft)", again["3"]["ok"] == sl["stages"]["3"]["ok"] and again["3"]["ttft_s"]["95"] == sl["stages"]["3"]["ttft_s"]["95"])

    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
