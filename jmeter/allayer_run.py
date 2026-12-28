#!/usr/bin/env python3
"""Open-loop streaming load runner + driver-side KV/queue/GPU sampler for the all-layer comparison (stdlib only; runs on the CPU driver).

    python3 jmeter/allayer_run.py replay  --base http://W:8080 --corpus C --schedule S --stage-s 1800 --out DIR [--hard-stop-s N]
    python3 jmeter/allayer_run.py quality --base http://W:8080 --quality Q.jsonl --out DIR [--concurrency 4]
    python3 jmeter/allayer_run.py summarize --out DIR --stage-s 1800        # recompute stage summaries from requests.jsonl alone

Why not JMeter: stock JMeter samplers are closed-loop (a slow server slows the offered load) and cannot see the first token or token gaps.
Here every scheduled arrival becomes its own asyncio task started at  t0 + offset  whether or not earlier requests finished (open loop), so a slow
server shows up as queueing, lateness-free arrivals and a growing in-flight count, never as less offered load. Arrival `lateness_ms` (actual send minus
scheduled send) is recorded per request, so a driver that falls behind is visible instead of silently reducing the load.

requests.jsonl (one line per scheduled arrival, written as it completes):
  idx id cls stage t_sched t_send lateness_ms status ok err ttft_s e2e_s prompt_tokens completion_tokens chunks itl_ms[] (per-chunk gaps) decode_s text(every Nth)
telemetry.jsonl (1 Hz): vLLM running/waiting requests, KV-cache usage fraction, preemptions, token counters, GPU MiB/util; plugin snapshot every 10 s.
stage_summary.json: per stage offered/achieved req/s, ok/failed/timeouts, TTFT / e2e / decode p50/p95/p99, ITL p50/p95/p99, tokens/s, max in-flight, KV usage, waiting.
"""
import argparse
import asyncio
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100.0
    f = math.floor(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


# ----------------------------------------------------------------------------- one streamed request over a raw socket
async def _read_chunked(reader):
    """Yield the body of an HTTP/1.1 chunked response piece by piece."""
    while True:
        line = await reader.readline()
        if not line:
            return
        n = int(line.split(b";")[0].strip() or b"0", 16)
        if n == 0:
            return
        data = await reader.readexactly(n)
        await reader.readexactly(2)
        yield data


async def stream_request(host, port, model, row, timeout_s, keep_text):
    """-> record dict. Never raises: every failure is a recorded status. ttft = first content token, itl = gaps between content chunks."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": row["prompt"]}], "max_tokens": row["max_tokens"], "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}}).encode()
    rec = {"status": None, "ok": False, "err": None, "ttft_s": None, "e2e_s": None, "prompt_tokens": None, "completion_tokens": None, "chunks": 0, "itl_ms": []}
    t_start = time.perf_counter()
    text, last, buf = [], None, b""
    writer = None

    async def go():
        nonlocal last, buf, writer
        reader, writer = await asyncio.open_connection(host, port)
        writer.write(f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\n"
                     f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        lines = head.decode("latin1").split("\r\n")
        rec["status"] = int(lines[0].split()[1])
        hdr = {l.split(":", 1)[0].lower(): l.split(":", 1)[1].strip() for l in lines[1:] if ":" in l}
        chunked = hdr.get("transfer-encoding", "").lower() == "chunked"

        async def pieces():
            if chunked:
                async for d in _read_chunked(reader):
                    yield d
            else:
                while True:
                    d = await reader.read(65536)
                    if not d:
                        return
                    yield d
        async for d in pieces():
            buf += d
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    if rec["status"] != 200 and line:
                        rec["err"] = (rec["err"] or "") + line.decode("utf-8", "replace")[:200]
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    j = json.loads(payload)
                except ValueError:
                    continue
                if j.get("usage"):
                    rec["prompt_tokens"], rec["completion_tokens"] = j["usage"].get("prompt_tokens"), j["usage"].get("completion_tokens")
                for ch in j.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if piece:
                        now = time.perf_counter()
                        if rec["ttft_s"] is None:
                            rec["ttft_s"] = now - t_start
                        else:
                            rec["itl_ms"].append(round((now - last) * 1000, 2))
                        last = now
                        rec["chunks"] += 1
                        if keep_text:
                            text.append(piece)
        if rec["status"] != 200 and rec["err"] is None and buf:
            rec["err"] = buf.decode("utf-8", "replace")[:200]
    try:
        await asyncio.wait_for(go(), timeout_s)
        rec["ok"] = rec["status"] == 200 and rec["ttft_s"] is not None
        if not rec["ok"] and rec["err"] is None:
            rec["err"] = "no content tokens" if rec["status"] == 200 else f"http {rec['status']}"
    except asyncio.TimeoutError:
        rec["status"], rec["err"] = rec["status"] or 0, f"timeout after {timeout_s:.0f}s"
        rec["timeout"] = True
    except asyncio.CancelledError:
        rec["err"], rec["cancelled"] = "cancelled (run ended)", True
    except Exception as e:                                                       # noqa: BLE001
        rec["status"] = rec["status"] or 0
        rec["err"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:                                                    # noqa: BLE001
                pass
    rec["e2e_s"] = time.perf_counter() - t_start
    if rec["ttft_s"] is not None:
        rec["decode_s"] = rec["e2e_s"] - rec["ttft_s"]
    if keep_text:
        rec["text"] = "".join(text)[:4000]
    return rec


# ----------------------------------------------------------------------------- telemetry (driver-side, independent of vLLM's own logging)
class Telemetry:
    def __init__(self, base, out, period=1.0, plugin_every=10, ports=None, names=None, gpu_path="/lab/gpu"):
        self.base, self.out, self.period, self.plugin_every = base.rstrip("/"), out, period, plugin_every
        self.ports, self.names, self.gpu_path = ports or [], names or [], gpu_path   # MIG pilot: one vLLM per replica port, behind the worker proxy
        self.stop = threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True)
        self.errors = 0

    def get(self, path, timeout=4):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    def run(self):
        n = 0
        with open(self.out, "a", buffering=1) as f:
            while not self.stop.is_set():
                rec = {"ts": time.time()}
                if self.ports:                                                   # merged samples: keys prefixed "p<port>|", so sums/maxes span replicas
                    merged, per = {}, {}
                    for pt in self.ports:
                        try:
                            v = self.get(f"/lab/admin/vllm_metrics?port={pt}")
                            per[str(pt)] = v.get("samples") or {}
                            merged.update({f"p{pt}|{k}": x for k, x in (v.get("samples") or {}).items()})
                        except Exception as e:                                   # noqa: BLE001
                            rec[f"vllm_{pt}_err"] = f"{type(e).__name__}: {e}"[:120]
                            self.errors += 1
                    rec["vllm"] = {"samples": merged}
                for key, path in ((("gpu", self.gpu_path),) if self.ports else (("vllm", "/lab/admin/vllm_metrics"), ("gpu", self.gpu_path))):
                    try:
                        rec[key] = self.get(path)
                    except Exception as e:                                       # noqa: BLE001
                        rec[key + "_err"] = f"{type(e).__name__}: {e}"[:120]
                        self.errors += 1
                if n % self.plugin_every == 0:
                    for nm in (self.names or [None]):
                        try:
                            m = self.get(f"/lab/admin/replica_metrics?name={nm}" if nm else "/lab/metrics", timeout=8)
                            rec["plugin" + (f"_{nm}" if nm else "")] = {"activity": m.get("activity"), "coverage": m.get("coverage"), "layers": m.get("layers")}
                        except Exception as e:                                   # noqa: BLE001
                            rec["plugin_err"] = f"{type(e).__name__}: {e}"[:120]
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
                self.stop.wait(self.period)

    def start(self):
        self.th.start()

    def finish(self):
        self.stop.set()
        self.th.join(10)


def _metric(samples, *needles, default=None, agg=sum):
    vals = [v for k, v in (samples or {}).items() if all(n in k for n in needles) and not k.endswith("_created")]
    return agg(vals) if vals else default


def telemetry_view(path):
    """-> list of (ts, running, waiting, kv_usage, preempt_total, gpu_mib) from telemetry.jsonl (None where the metric name was not found)."""
    rows = []
    try:
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            s = (r.get("vllm") or {}).get("samples")
            rows.append((r["ts"], _metric(s, "num_requests_running"), _metric(s, "num_requests_waiting"),
                         _metric(s, "kv_cache_usage", agg=max) if _metric(s, "kv_cache_usage") is not None else _metric(s, "gpu_cache_usage", agg=max),
                         _metric(s, "preempt"), (r.get("gpu") or {}).get("memory_used_mib")))
    except OSError:
        pass
    return rows


# ----------------------------------------------------------------------------- summaries
def summarize(out, stage_s, t0_epoch=None):
    reqs = [json.loads(l) for l in open(Path(out) / "requests.jsonl") if l.strip()]
    tel = telemetry_view(Path(out) / "telemetry.jsonl")
    stages = {}
    for r in reqs:
        stages.setdefault(r["stage"], []).append(r)
    res = {}
    for st in sorted(stages):
        rs = stages[st]
        ok = [r for r in rs if r["ok"]]
        t_lo, t_hi = st * stage_s, (st + 1) * stage_s
        itl = [x for r in ok for x in r["itl_ms"]]
        toks = sum(r.get("completion_tokens") or r["chunks"] for r in ok)
        ptoks = sum(r.get("prompt_tokens") or 0 for r in ok)
        win = [t for t in tel if t0_epoch and t0_epoch + t_lo <= t[0] < t0_epoch + t_hi]
        col = lambda i: [t[i] for t in win if t[i] is not None]                    # noqa: E731
        kv, wait, run, pre = col(3), col(2), col(1), col(4)
        res[st] = {
            "stage": st, "scheduled": len(rs), "ok": len(ok), "failed": len(rs) - len(ok), "timeouts": sum(1 for r in rs if r.get("timeout")),
            "error_rate": round((len(rs) - len(ok)) / len(rs), 4) if rs else None,
            "offered_req_per_s": round(len(rs) / stage_s, 4), "completed_req_per_s": round(len(ok) / stage_s, 4),
            "out_tok_per_s": round(toks / stage_s, 2), "in_tok_per_s": round(ptoks / stage_s, 1),
            "ttft_s": {p: pct([r["ttft_s"] for r in ok], p) for p in (50, 95, 99)},
            "e2e_s": {p: pct([r["e2e_s"] for r in ok], p) for p in (50, 95, 99)},
            "decode_s": {p: pct([r["decode_s"] for r in ok if r.get("decode_s") is not None], p) for p in (50, 95, 99)},
            "itl_ms": {p: pct(itl, p) for p in (50, 95, 99)},
            "mean_itl_per_request_ms_p95": pct([sum(r["itl_ms"]) / len(r["itl_ms"]) for r in ok if r["itl_ms"]], 95),
            "lateness_ms": {"p95": pct([r["lateness_ms"] for r in rs], 95), "max": max((r["lateness_ms"] for r in rs), default=None)},
            "telemetry": {"samples": len(win), "kv_usage_max": max(kv, default=None), "kv_usage_mean": (sum(kv) / len(kv)) if kv else None,
                          "running_max": max(run, default=None), "waiting_max": max(wait, default=None), "waiting_mean": (sum(wait) / len(wait)) if wait else None,
                          "preemptions_in_stage": (max(pre) - min(pre)) if len(pre) > 1 else None,
                          "gpu_mib_max": max(col(5), default=None)},
        }
        reps = sorted({r.get("replica") for r in rs if r.get("replica") is not None})
        if len(reps) > 1:
            res[st]["by_replica"] = {}
            for rp in reps:
                rr = [r for r in rs if r.get("replica") == rp]
                ok_r = [r for r in rr if r["ok"]]
                res[st]["by_replica"][str(rp)] = {"scheduled": len(rr), "ok": len(ok_r), "timeouts": sum(1 for r in rr if r.get("timeout")),
                                                  "out_tok_per_s": round(sum(r.get("completion_tokens") or r["chunks"] for r in ok_r) / stage_s, 2),
                                                  "ttft_s": {p: pct([r["ttft_s"] for r in ok_r], p) for p in (50, 95)},
                                                  "itl_ms": {p: pct([x for r in ok_r for x in r["itl_ms"]], p) for p in (50, 95)}}
    return res


# ----------------------------------------------------------------------------- replay
async def replay(a):
    corpus = {}
    for l in open(a.corpus):
        r = json.loads(l)
        corpus[r["id"]] = r
    sched = []
    for l in open(a.schedule):
        i, t, s, rid = l.rstrip("\n").split("\t")
        sched.append((int(i), float(t), int(s), rid))
    if a.limit:
        sched = sched[:a.limit]
    missing = [rid for _, _, _, rid in sched if rid not in corpus]
    if missing:
        raise SystemExit(f"schedule references {len(missing)} prompts that are not in the corpus (first: {missing[0]})")
    total_s = (max(s for _, _, s, _ in sched) + 1) * a.stage_s
    bases = [b.strip() for b in a.base.split(",") if b.strip()]
    targets = [(urlparse(b).hostname, urlparse(b).port or 80) for b in bases]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ports = [int(x) for x in a.replica_ports.split(",")] if a.replica_ports else []
    names = [x for x in a.replica_names.split(",")] if a.replica_names else []
    tel = Telemetry(a.telemetry_base or bases[0], out / "telemetry.jsonl", ports=ports, names=names, gpu_path=a.gpu_path)
    tel.start()
    fout = open(out / "requests.jsonl", "a", buffering=1)
    loop = asyncio.get_running_loop()
    inflight, peak, tasks, done_n = [0], [0], set(), [0]
    stopping = [False]
    t0_perf, t0_epoch = time.perf_counter(), time.time()
    (out / "run_clock.json").write_text(json.dumps({"t0_epoch": t0_epoch, "stage_s": a.stage_s, "arrivals": len(sched), "schedule": str(a.schedule),
                                                    "base": a.base, "bases": bases, "assignment": "round-robin by arrival order", "request_timeout_s": a.request_timeout_s, "total_s": total_s}))

    def on_sig():
        stopping[0] = True
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, on_sig)

    async def one(idx, t_off, stage, rid, rep):
        host, port = targets[rep]
        t_send = time.perf_counter() - t0_perf
        late_ms = max(0.0, (t_send - t_off) * 1000)
        inflight[0] += 1
        peak[0] = max(peak[0], inflight[0])
        row = corpus[rid]
        try:
            rec = await stream_request(host, port, a.model, row, a.request_timeout_s, keep_text=(idx % a.save_text_every == 0))
        finally:
            inflight[0] -= 1
        rec.update(idx=idx, id=rid, cls=row["cls"], stage=stage, t_sched=t_off, t_send=round(t_send, 4), lateness_ms=round(late_ms, 2),
                   in_tokens_est=row.get("in_tokens_est"), max_tokens=row["max_tokens"], inflight_at_send=inflight[0] + 1)
        if len(targets) > 1:
            rec["replica"] = rep
        rec["itl_ms"] = [round(x, 1) for x in rec["itl_ms"]]
        fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
        done_n[0] += 1

    async def progress():
        while True:
            await asyncio.sleep(60)
            print(f"[{time.strftime('%H:%M:%S')}] t={time.perf_counter() - t0_perf:7.0f}s sent={len(sched) - len(pending)} done={done_n[0]} in_flight={inflight[0]} peak={peak[0]}", flush=True)
    pending = list(sched)
    pt = asyncio.create_task(progress())
    for k, (idx, t_off, stage, rid) in enumerate(sched):                 # OPEN LOOP: sleep to the scheduled time, spawn, never wait for completion
        if stopping[0]:
            break
        delay = t0_perf + t_off - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        pending.pop(0)
        t = asyncio.create_task(one(idx, t_off, stage, rid, k % len(targets)))
        tasks.add(t)
        t.add_done_callback(tasks.discard)
    # all arrivals sent (or SIGTERM): drain, bounded by the hard stop and the per-request timeout
    hard = t0_perf + (a.hard_stop_s if a.hard_stop_s else total_s + a.request_timeout_s + 30)
    while tasks and time.perf_counter() < hard and not stopping[0]:
        await asyncio.sleep(1)
    for t in list(tasks):
        t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    pt.cancel()
    tel.finish()
    fout.close()
    summ = summarize(out, a.stage_s, t0_epoch)
    never_sent = [rid for _, _, _, rid in pending]
    doc = {"stages": summ, "arrivals_scheduled": len(sched), "never_sent_due_to_stop": len(never_sent),
           "sent_but_unrecorded": (len(sched) - len(never_sent)) - done_n[0],             "peak_in_flight": peak[0],     # sent_but_unrecorded: tasks cancelled before their first step ran
           "stopped_by_signal": stopping[0],
           "telemetry_errors": tel.errors, "wall_s": round(time.perf_counter() - t0_perf, 1)}
    (out / "stage_summary.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "stages"}))
    for st, s in summ.items():
        print(f"stage {st}: offered {s['offered_req_per_s']}/s ok {s['ok']}/{s['scheduled']} ttft p95 {s['ttft_s'][95]} itl p95 {s['itl_ms'][95]} e2e p95 {s['e2e_s'][95]}")
    return 0


# ----------------------------------------------------------------------------- quality (same set both modes, non-streaming, outputs saved)
def quality(a):
    import concurrent.futures as cf
    import benchlib
    items = [json.loads(l) for l in open(a.quality)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def one(it):
        body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": it["max_tokens"], "temperature": 0}).encode()
        t0 = time.time()
        try:
            req = urllib.request.Request(a.base.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=a.timeout_s) as r:
                j = json.loads(r.read())
            text = j["choices"][0]["message"].get("content") or ""
            parsed, ok = benchlib.grade(text, it["answer"])
            return {"id": it["id"], "ctx_tokens": it["ctx_tokens"], "expected": it["answer"], "parsed": parsed, "correct": ok, "text": text[-1500:],
                    "finish": j["choices"][0].get("finish_reason"), "s": round(time.time() - t0, 2)}
        except Exception as e:                                                   # noqa: BLE001
            return {"id": it["id"], "ctx_tokens": it["ctx_tokens"], "expected": it["answer"], "parsed": None, "correct": False, "error": f"{type(e).__name__}: {e}"[:200]}
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(one, items))
    with open(out / "quality_outputs.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    short = [r for r in res if r["ctx_tokens"] == 0]
    needle = [r for r in res if r["ctx_tokens"]]
    summ = {"short": {"n": len(short), "correct": sum(r["correct"] for r in short)}, "needle": {"n": len(needle), "correct": sum(r["correct"] for r in needle)},
            "errors": sum(1 for r in res if r.get("error")),
            "needle_by_ctx": {str(c): sum(r["correct"] for r in needle if r["ctx_tokens"] == c) for c in sorted({r["ctx_tokens"] for r in needle})}}
    (out / "quality_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay", "quality", "summarize"])
    ap.add_argument("--base")
    ap.add_argument("--model", default="qwen4-int4")
    ap.add_argument("--telemetry-base", help="proxy URL for telemetry when --base lists replica endpoints (default: the first base)")
    ap.add_argument("--replica-ports", default="", help="vLLM ports of the replicas, polled through the proxy for KV/queue metrics")
    ap.add_argument("--replica-names", default="", help="replica names (r1,r2) whose expert-cache snapshots are sampled")
    ap.add_argument("--gpu-path", default="/lab/gpu", help="proxy path for GPU memory samples (/lab/admin/gpu_mem in MIG mode)")
    ap.add_argument("--corpus")
    ap.add_argument("--schedule")
    ap.add_argument("--quality")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage-s", type=float, default=1800)
    ap.add_argument("--request-timeout-s", type=float, default=900)
    ap.add_argument("--hard-stop-s", type=float, default=0, help="absolute end (seconds from start): cancel anything still running")
    ap.add_argument("--save-text-every", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout-s", type=float, default=600)
    a = ap.parse_args()
    if a.cmd == "replay":
        return asyncio.run(replay(a))
    if a.cmd == "quality":
        return quality(a)
    clk = json.loads((Path(a.out) / "run_clock.json").read_text())
    print(json.dumps(summarize(a.out, a.stage_s, clk["t0_epoch"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
