#!/usr/bin/env python3
"""Streaming client: time-to-first-token, inter-token latency, tokens/s, and the generated text (for parity).

JMeter (qwen4_chat.jmx) sends NON-streaming requests, so it can only measure whole-response time. This probe is what
measures first-output timing. It uses the same seeded prompts, the same generation settings and the same lab-proxy
headers, so its rows line up with the JMeter rows of the same phase.

Library:  run_probe(base_url, rows, concurrency, max_tokens, ...) -> list of per-request records
CLI:      python3 stream_probe.py --base http://127.0.0.1:8080 --prompts data/prompts.jsonl --domains tech_gpu,travel \
                 --n 24 --concurrency 4 --max-tokens 128 --out results/probe.jsonl
          python3 stream_probe.py ... --parity       # fixed parity set, temperature 0, logprobs on (compare modes with parity.py)

Timing definitions (all from the client's clock, measured around the proxy -> vLLM path):
  ttft_s   request sent -> first SSE chunk that carries generated text
  itl_ms   gaps between consecutive text chunks (vLLM emits one chunk per decoded token unless it batches several)
  e2e_s    request sent -> [DONE]
  tok_per_s completion_tokens / (e2e_s - ttft_s)   (decode rate, excludes the prefill wait)
"""
import argparse
import concurrent.futures
import http.client
import json
import random
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

PARITY_DOMAINS = ("tech_gpu", "travel", "finance", "health_bio", "humanities")


def one_request(base, row, max_tokens, temperature, seed, model, phase, run, logprobs, timeout=900):
    u = urlparse(base)
    body = {"model": model, "messages": [{"role": "user", "content": row["text"]}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 0
    rec = {"prompt_id": row["id"], "domain": row["domain"], "length": row["length"], "phase": phase, "run": run,
           "t_send": time.time(), "ok": False}
    t0 = time.perf_counter()
    try:
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={
            "Content-Type": "application/json", "X-Lab-Phase": phase, "X-Lab-Domain": row["domain"],
            "X-Lab-Prompt-Id": row["id"], "X-Lab-Run": run})
        r = c.getresponse()
        rec["status"] = r.status
        if r.status != 200:
            rec["error"] = r.read(2000).decode("utf-8", "replace")
            return rec
        text, arrivals, lps, usage, finish = [], [], [], None, None
        buf = b""
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                evt, buf = buf.split(b"\n\n", 1)
                for line in evt.split(b"\n"):
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    j = json.loads(data)
                    if j.get("usage"):
                        usage = j["usage"]
                    for ch in j.get("choices", []):
                        delta = (ch.get("delta") or {}).get("content")
                        if delta:
                            text.append(delta)
                            arrivals.append(time.perf_counter() - t0)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        lp = ch.get("logprobs")
                        if lp and lp.get("content"):
                            lps.extend(round(x["logprob"], 4) for x in lp["content"])
        t_end = time.perf_counter() - t0
        rec.update(ok=True, e2e_s=round(t_end, 4), text="".join(text), finish_reason=finish, chunks=len(arrivals),
                   prompt_tokens=(usage or {}).get("prompt_tokens"), completion_tokens=(usage or {}).get("completion_tokens"))
        if arrivals:
            rec["ttft_s"] = round(arrivals[0], 4)
            rec["itl_ms"] = [round((b - a) * 1000, 2) for a, b in zip(arrivals, arrivals[1:])]
            n = rec["completion_tokens"] or len(arrivals)
            dt = t_end - arrivals[0]
            rec["tok_per_s"] = round((n - 1) / dt, 3) if dt > 0 and n > 1 else None
        if lps:
            rec["logprobs"] = lps
    except Exception as e:                                                       # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def run_probe(base, rows, concurrency, max_tokens, temperature=0.0, seed=1234, model="qwen4-int4", phase="probe",
              run="run", logprobs=False, out_path=None, log=print):
    """Closed-loop: `concurrency` workers pull the next row until the list is exhausted (same discipline as JMeter)."""
    lock, it, done, out = threading.Lock(), iter(rows), [0], []
    f = open(out_path, "a") if out_path else None

    def worker():
        while True:
            with lock:
                row = next(it, None)
            if row is None:
                return
            rec = one_request(base, row, max_tokens, temperature, seed, model, phase, run, logprobs)
            with lock:
                out.append(rec)
                done[0] += 1
                if f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                if done[0] % 10 == 0 or done[0] == len(rows):
                    log(f"  [{phase}] {done[0]}/{len(rows)} streamed")

    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        for fut in [pool.submit(worker) for _ in range(concurrency)]:
            fut.result()
    if f:
        f.close()
    return out


def parity_rows(prompts, n_per_domain=4):
    """Fixed, order-stable set: the first n short eval prompts of every domain (same in every mode)."""
    rows = []
    for dom in PARITY_DOMAINS:
        rows += [r for r in prompts if r["domain"] == dom and r["split"] == "eval" and r["length"] == "short"][:n_per_domain]
    return rows


def summarize(recs):
    ok = [r for r in recs if r.get("ok")]
    def q(vals, p):
        vals = sorted(vals)
        return None if not vals else vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))]
    ttft = [r["ttft_s"] for r in ok if "ttft_s" in r]
    itl = [x for r in ok for x in r.get("itl_ms", [])]
    tps = [r["tok_per_s"] for r in ok if r.get("tok_per_s")]
    return {"requests": len(recs), "ok": len(ok), "errors": len(recs) - len(ok),
            "ttft_s": {p: q(ttft, v) for p, v in (("p50", .5), ("p95", .95), ("p99", .99))},
            "itl_ms": {p: q(itl, v) for p, v in (("p50", .5), ("p95", .95), ("p99", .99))},
            "tok_per_s_per_request": {"p50": q(tps, .5), "p5": q(tps, .05)},
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in ok)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--prompts", default=str(Path(__file__).parent / "data" / "prompts.jsonl"))
    ap.add_argument("--domains", default=",".join(PARITY_DOMAINS))
    ap.add_argument("--split", default="eval")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--parity", action="store_true", help="fixed parity set, temperature 0, logprobs on")
    ap.add_argument("--phase", default="probe")
    ap.add_argument("--run", default="run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    if a.parity:
        rows, a.temperature = parity_rows(prompts), 0.0
    else:
        doms = a.domains.split(",")
        rows = [r for r in prompts if r["domain"] in doms and r["split"] == a.split]
        random.Random(a.seed).shuffle(rows)
        rows = rows[:a.n]
    recs = run_probe(a.base, rows, a.concurrency, a.max_tokens, a.temperature, a.seed, phase=a.phase, run=a.run,
                     logprobs=a.parity, out_path=a.out)
    print(json.dumps(summarize(recs), indent=1))
    sys.exit(0 if all(r.get("ok") for r in recs) else 1)
