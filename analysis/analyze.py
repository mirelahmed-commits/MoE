#!/usr/bin/env python3
"""Turn a campaign directory (jmeter/run_experiments.py output) + the worker's evidence into publication-ready tables.

    python3 analysis/analyze.py CAMPAIGN_DIR [--worker WORKER_EVIDENCE_DIR] [--out OUT] [--gpu-hourly 2.2421] [--topk 64]

CAMPAIGN_DIR  results/<label>/driver  (or wherever run_experiments.py wrote: contains campaign.json, <phase>/...)
WORKER        results/<label>/worker  (contains trace/{cache_events.jsonl,phases.jsonl,requests.jsonl,gpu.csv,router.jsonl})

Everything below is computed from RAW files; nothing is estimated except cost (prices are arguments).
  phases.csv              one row per phase: latency p50/p95/p99 (JMeter, whole-response), throughput, tokens/s, errors,
                          tier hit rates, S3 GETs/bytes/latency, host->device latency, evictions, GPU memory, cost
  domain_overlap.csv      pairwise cosine + top-K Jaccard of per-domain expert-selection frequency
  retention_D.json        experiment D: how many of the tech experts were still in L1/L2 when tech returned
  experiment_F.csv        preload arms side by side
  s3_latency_by_phase.csv per-GET S3 latency distribution, host->device copy latency (from cache_events.jsonl)
  trace_summary.json      prefill vs decode expert selections, consecutive-token reuse, mixing-weight statistics (T phases)
  REPORT.md               the tables above as markdown
JMeter measures WHOLE-RESPONSE time of non-streaming requests. First-token and inter-token latency come only from the
stream_summary.json files (stream_probe.py).
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

CACHE_FIELDS = ["acquires", "experts_requested", "gpu_hits", "gpu_misses", "host_hits", "host_misses", "s3_gets", "s3_bytes",
                "s3_seconds", "s3_wall_seconds", "h2d_copies", "h2d_bytes", "h2d_seconds", "h2d_ram_copies", "h2d_ram_seconds",
                "d2h_copies", "d2h_seconds", "convert_seconds", "evictions_gpu", "evictions_host", "busy_waits", "bypass_loads"]


def q(vals, p):
    vals = sorted(vals)
    return None if not vals else vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))]


def jload(path, default=None):
    try:
        return json.load(open(path))
    except (FileNotFoundError, ValueError):
        return default


def cache_delta(before, after, origin="inference"):
    """Sum over instrumented layers of (after - before) for one accounting origin."""
    out = Counter()
    for li, la in (after.get("layers") or {}).items():
        lb = (before.get("layers") or {}).get(li)
        for k in CACHE_FIELDS:
            a = la["cache"]["by_origin"][origin].get(k, 0)
            b = lb["cache"]["by_origin"][origin].get(k, 0) if lb else 0
            out[k] += a - b
    return out


def route_delta(before, after, key="route"):
    tot = None
    for li, la in (after.get("layers") or {}).items():
        a = la["stats"]["inference"][key]
        b = ((before.get("layers") or {}).get(li) or {}).get("stats", {}).get("inference", {}).get(key) or [0] * len(a)
        d = [x - y for x, y in zip(a, b)]
        tot = d if tot is None else [x + y for x, y in zip(tot, d)]
    return tot


def stat_delta(before, after, k):
    t = 0
    for li, la in (after.get("layers") or {}).items():
        a = la["stats"]["inference"][k]
        b = ((before.get("layers") or {}).get(li) or {}).get("stats", {}).get("inference", {}).get(k, 0)
        t += a - b
    return t


def read_jtl(path):
    rows = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r.get("label") or "").startswith("chat "):
                    rows.append(r)
    except FileNotFoundError:
        pass
    return rows


def cosine(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return None if na == 0 or nb == 0 else sum(x * y for x, y in zip(a, b)) / (na * nb)


def topk(v, k):
    return set(sorted(range(len(v)), key=lambda e: (-v[e], e))[:k])


def analyze_phase(d, a):
    ph = jload(d / "phase.json")
    if not ph:
        return None
    before, after = jload(d / "metrics_before.json", {}), jload(d / "metrics_after.json", {})
    row = {"phase": ph["name"], "domains": "+".join(ph["domains"]), "threads": ph["threads"], "prompts": ph["rows"],
           "wall_s": round(ph["t_end"] - ph["t_start"], 2), "mode": after.get("mode")}
    for k in ("arm", "preloaded", "concurrency", "epoch"):
        if k in ph:
            row[k] = ph[k]
    jtl = read_jtl(d / "jmeter" / "run.jtl")
    out_tokens = 0
    if jtl:
        el = [float(r["elapsed"]) for r in jtl]
        ok = [r for r in jtl if r["success"] == "true"]
        t0 = min(int(r["timeStamp"]) for r in jtl)
        t1 = max(int(r["timeStamp"]) + int(r["elapsed"]) for r in jtl)
        wall = max((t1 - t0) / 1000, 1e-9)
        out_tokens = sum(max(int(r.get("out_tokens", "-1") or -1), 0) for r in ok)
        in_tokens = sum(max(int(r.get("in_tokens", "-1") or -1), 0) for r in ok)
        row.update(jmeter_n=len(jtl), jmeter_errors=len(jtl) - len(ok), http_codes=dict(Counter(r["responseCode"] for r in jtl)).__repr__(),
                   lat_mean_ms=round(sum(el) / len(el), 1), lat_p50_ms=q(el, .5), lat_p95_ms=q(el, .95), lat_p99_ms=q(el, .99),
                   lat_max_ms=max(el), req_per_s=round(len(jtl) / wall, 3), out_tokens=out_tokens, in_tokens=in_tokens,
                   out_tok_per_s=round(out_tokens / wall, 2), jmeter_wall_s=round(wall, 2))
        by = defaultdict(list)
        for r in jtl:
            by[r.get("domain", "?")].append(float(r["elapsed"]))
        row["lat_p50_by_domain_ms"] = json.dumps({k: q(v, .5) for k, v in by.items()})
    sm = jload(d / "stream_summary.json")
    if sm:
        row.update(stream_ok=sm["ok"], ttft_p50_s=sm["ttft_s"]["p50"], ttft_p95_s=sm["ttft_s"]["p95"], ttft_p99_s=sm["ttft_s"]["p99"],
                   itl_p50_ms=sm["itl_ms"]["p50"], itl_p95_ms=sm["itl_ms"]["p95"], itl_p99_ms=sm["itl_ms"]["p99"],
                   stream_tok_per_s_p50=sm["tok_per_s_per_request"]["p50"])
        out_tokens = out_tokens or sm["completion_tokens"]
    c = cache_delta(before, after, "inference")
    if c["acquires"] or c["s3_gets"]:
        gl, hl = c["gpu_hits"] + c["gpu_misses"], c["host_hits"] + c["host_misses"]
        row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k in ("gpu_hits", "gpu_misses", "host_hits", "host_misses", "s3_gets", "s3_bytes", "evictions_gpu", "evictions_host", "bypass_loads", "busy_waits")})
        row.update(gpu_hit_rate=round(c["gpu_hits"] / gl, 4) if gl else None, ram_hit_rate=round(c["host_hits"] / hl, 4) if hl else None,
                   s3_mean_ms=round(c["s3_seconds"] / c["s3_gets"] * 1000, 2) if c["s3_gets"] else None,
                   h2d_mean_ms=round(c["h2d_seconds"] / c["h2d_copies"] * 1000, 3) if c["h2d_copies"] else None,
                   h2d_ram_mean_ms=round(c["h2d_ram_seconds"] / c["h2d_ram_copies"] * 1000, 3) if c["h2d_ram_copies"] else None,
                   convert_s=round(c["convert_seconds"], 3), s3_seconds_sum=round(c["s3_seconds"], 3), s3_wall_s=round(c["s3_wall_seconds"], 3))
    pc = Counter()
    for li, la in (after.get("layers") or {}).items():
        lb = ((before.get("layers") or {}).get(li) or {}).get("cache", {}).get("by_origin", {}).get("preload", {})
        for k in ("s3_gets", "s3_bytes", "s3_seconds"):
            pc[k] += la["cache"]["by_origin"]["preload"][k] - lb.get(k, 0)
    stp = stat_delta(before, after, "steps")
    if stp:
        row.update(moe_steps=stp, prefill_steps=stat_delta(before, after, "prefill_steps"), decode_steps=stat_delta(before, after, "decode_steps"),
                   prefill_tokens=stat_delta(before, after, "prefill_tokens"), decode_tokens=stat_delta(before, after, "decode_tokens"),
                   distinct_experts_per_step=round(stat_delta(before, after, "distinct_sum") / stp, 2),
                   host_sync_s=round(stat_delta(before, after, "host_sync_s"), 3), acquire_s=round(stat_delta(before, after, "acquire_s"), 3),
                   extra_chunks=stat_delta(before, after, "extra_chunks"))
        cp = stat_delta(before, after, "consec_pairs")
        if cp:
            row["consecutive_token_expert_reuse"] = round(stat_delta(before, after, "consec_shared") / max(stat_delta(before, after, "consec_topk"), 1), 4)
            row["consec_pairs_n1_decode"] = cp
    g = after.get("gpu") or {}
    if g:
        row.update(torch_allocated_mib=round(g["allocated"] / 2**20, 1), torch_reserved_mib=round(g["reserved"] / 2**20, 1),
                   torch_max_allocated_mib=round(g["max_allocated"] / 2**20, 1))
    smi = after.get("gpu_nvidia_smi") or {}
    if "memory_used_mib" in smi:
        row["nvidia_smi_used_mib"] = smi["memory_used_mib"]
    # cost: compute time at the GPU hourly rate (+ driver) + S3 requests triggered (inference + preload)
    gets = c["s3_gets"] + pc["s3_gets"]
    cost = ph and (ph["t_end"] - ph["t_start"]) / 3600 * (a.gpu_hourly + a.driver_hourly) + gets / 1000 * a.s3_get_per_1000
    row.update(cost_usd=round(cost, 5), s3_requests_usd=round(gets / 1000 * a.s3_get_per_1000, 6),
               usd_per_million_output_tokens=round(cost / out_tokens * 1e6, 2) if out_tokens else None,
               preload_s3_gets=pc["s3_gets"], preload_s3_mib=round(pc["s3_bytes"] / 2**20, 1))
    freq = route_delta(before, after)
    return row, freq, before, after, ph


def worker_tables(wdir, rows_by_phase, a, out):
    """Per-phase S3 / host->device latency distributions straight from the plugin's per-transfer event log, and trace stats."""
    t = Path(wdir) / "trace"
    marks = {}
    for line in open(t / "phases.jsonl") if (t / "phases.jsonl").exists() else []:
        j = json.loads(line)
        marks.setdefault(j["name"], {})[j["event"]] = j["ts"]
    ev = [json.loads(l) for l in open(t / "cache_events.jsonl")] if (t / "cache_events.jsonl").exists() else []
    res = []
    for name, m in sorted(marks.items(), key=lambda kv: kv[1].get("start", 0)):
        if "start" not in m or "end" not in m:
            continue
        sel = [e for e in ev if m["start"] <= e["ts"] <= m["end"] and e.get("origin") == "inference"]
        s3 = [e["s3_seconds"] * 1000 for e in sel if e["kind"] == "s3_get"]
        h2d = [e["h2d_seconds"] * 1000 for e in sel if e["kind"] == "s3_get"] + [e["seconds"] * 1000 for e in sel if e["kind"] == "ram_to_gpu"]
        ram = [e["seconds"] * 1000 for e in sel if e["kind"] == "ram_to_gpu"]
        d2h = [e["seconds"] * 1000 for e in sel if e["kind"] == "d2h"]
        res.append({"phase": name, "s3_gets": len(s3), "s3_ms_p50": q(s3, .5), "s3_ms_p95": q(s3, .95), "s3_ms_p99": q(s3, .99),
                    "s3_mib": round(sum(e["bytes"] for e in sel if e["kind"] == "s3_get") / 2**20, 1),
                    "h2d_ms_p50": q(h2d, .5), "h2d_ms_p95": q(h2d, .95), "ram_to_gpu_ms_p50": q(ram, .5), "ram_to_gpu_ms_p95": q(ram, .95),
                    "d2h_ms_p50": q(d2h, .5), "d2h_ms_p95": q(d2h, .95)})
    if res:
        write_csv(out / "s3_latency_by_phase.csv", res)
    gpu = []
    if (t / "gpu.csv").exists():
        import datetime as dt
        for r in csv.reader(open(t / "gpu.csv")):
            try:
                ts = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
                gpu.append((ts, float(r[1].strip().split()[0]), float(r[3].strip().split()[0])))
            except (ValueError, IndexError):
                continue
    for name, m in marks.items():
        w = [g for g in gpu if "start" in m and "end" in m and m["start"] <= g[0] <= m["end"]]
        if w and name in rows_by_phase:
            rows_by_phase[name].update(smi_mem_max_mib=max(x[1] for x in w), smi_mem_mean_mib=round(sum(x[1] for x in w) / len(w), 1),
                                       smi_util_mean_pct=round(sum(x[2] for x in w) / len(w), 1))
    return marks, ev


def trace_summary(wdir, marks, a):
    f = Path(wdir) / "trace" / "router.jsonl"
    if not f.exists():
        return None
    steps = [json.loads(l) for l in open(f)]
    out = {}
    for name, m in marks.items():
        if not name.startswith("T_trace_") or "start" not in m or "end" not in m:
            continue
        sel = [s for s in steps if m["start"] <= s["ts"] <= m["end"]]
        dec = [s for s in sel if s["n"] == 1]
        pre = [s for s in sel if s["n"] > 1]
        cnt = Counter()
        w_top, ents = [], []
        for s in sel:
            for ids, ws in zip(s["ids"], s["weights"]):
                cnt.update(ids)
                w_top.append(max(ws))
                ents.append(-sum(w * math.log(w) for w in ws if w > 0))
        shared = tot = 0
        for p, c in zip(dec, dec[1:]):
            if c["step"] == p["step"] + 1:
                a_, b_ = set(p["ids"][0]), set(c["ids"][0])
                shared += len(a_ & b_)
                tot += len(b_)
        pre_ids = Counter(e for s in pre for ids in s["ids"] for e in ids)
        dec_ids = Counter(e for s in dec for ids in s["ids"] for e in ids)
        out[name] = {"steps": len(sel), "decode_steps_n1": len(dec), "prefill_steps": len(pre),
                     "prefill_tokens": sum(s["n"] for s in pre), "decode_tokens": len(dec),
                     "distinct_experts_prefill": len(pre_ids), "distinct_experts_decode": len(dec_ids),
                     "consecutive_token_expert_reuse": round(shared / tot, 4) if tot else None,
                     "decode_experts_not_selected_in_prefill": len(set(dec_ids) - set(pre_ids)),
                     "mixing_weight_top1_mean": round(sum(w_top) / len(w_top), 4) if w_top else None,
                     "mixing_weight_entropy_mean_nats": round(sum(ents) / len(ents), 4) if ents else None,
                     "expert_frequency": [cnt.get(e, 0) for e in range(256)]}
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols):
    cols = [c for c in cols if any(c in r for r in rows)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("--worker")
    ap.add_argument("--out")
    ap.add_argument("--gpu-hourly", type=float, default=2.2421)
    ap.add_argument("--driver-hourly", type=float, default=0.0, help="0 when JMeter ran on your Mac")
    ap.add_argument("--s3-get-per-1000", type=float, default=0.0004)
    ap.add_argument("--topk", type=int, default=64)
    a = ap.parse_args()
    camp = Path(a.campaign)
    out = Path(a.out or camp / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    rows, rows_by, freq_by, ctx = [], {}, {}, {}
    for d in sorted(p for p in camp.iterdir() if p.is_dir() and (p / "phase.json").exists()):
        r = analyze_phase(d, a)
        if r:
            row, freq, before, after, ph = r
            rows.append(row)
            rows_by[row["phase"]] = row
            freq_by[row["phase"]] = (freq, ph)
            ctx[row["phase"]] = (before, after)
    rows.sort(key=lambda r: jload(camp / r["phase"] / "phase.json")["t_start"])

    marks = {}
    if a.worker:
        marks, _ = worker_tables(a.worker, rows_by, a, out)
    write_csv(out / "phases.csv", rows)
    json.dump(rows, open(out / "phases.json", "w"), indent=1)

    # ---- domain frequency, cross-domain overlap (token->expert assignments, from the plugin's own routing counters)
    dom_freq = {}
    for name, (freq, ph) in freq_by.items():
        if freq and len(ph["domains"]) == 1 and not name.startswith("F_"):
            d = ph["domains"][0]
            dom_freq[d] = [x + y for x, y in zip(dom_freq.get(d, [0] * len(freq)), freq)]
    doms = sorted(dom_freq)
    ov = [{"a": x, "b": y, "cosine": round(cosine(dom_freq[x], dom_freq[y]) or 0, 4),
           f"top{a.topk}_jaccard": round(len(topk(dom_freq[x], a.topk) & topk(dom_freq[y], a.topk)) / len(topk(dom_freq[x], a.topk) | topk(dom_freq[y], a.topk)), 4)}
          for i, x in enumerate(doms) for y in doms[i + 1:]]
    if ov:
        write_csv(out / "domain_overlap.csv", ov)
    json.dump({d: v for d, v in dom_freq.items()}, open(out / "domain_expert_frequency.json", "w"))

    # ---- experiment D: were tech experts still cached when tech returned?
    ret = None
    if "D_return_tech" in ctx and ("A_cold_tech" in freq_by):
        hot = [0] * 256
        for n in ("A_cold_tech", "B_warm_tech"):
            if n in freq_by and freq_by[n][0]:
                hot = [x + y for x, y in zip(hot, freq_by[n][0])]
        hotset = topk(hot, a.topk)
        before = ctx["D_return_tech"][0]
        lay = next(iter((before.get("layers") or {}).values()), None)
        if lay:
            gpu, host = set(lay["cache"]["gpu_resident"]), set(lay["cache"]["host_resident"])
            ret = {"top_k": a.topk, "hot_tech_experts_in_L1_at_D_start": len(hotset & gpu), "in_L2_at_D_start": len(hotset & host),
                   "in_neither_at_D_start": len(hotset - gpu - host),
                   "retention_fraction": round(len(hotset & (gpu | host)) / len(hotset), 4) if hotset else None,
                   "travel_phase_new_loads_s3_gets": rows_by.get("C_transition_travel", {}).get("s3_gets"),
                   "travel_phase_gpu_evictions": rows_by.get("C_transition_travel", {}).get("evictions_gpu"),
                   "D_s3_gets": rows_by["D_return_tech"].get("s3_gets"), "D_gpu_hit_rate": rows_by["D_return_tech"].get("gpu_hit_rate"),
                   "D_ram_hit_rate": rows_by["D_return_tech"].get("ram_hit_rate")}
            json.dump(ret, open(out / "retention_D.json", "w"), indent=1)

    f_rows = [r for r in rows if r["phase"].startswith("F_")]
    if f_rows:
        write_csv(out / "experiment_F.csv", [{k: r.get(k) for k in ("phase", "arm", "domains", "preloaded", "preload_s3_gets", "preload_s3_mib", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "s3_gets", "gpu_hit_rate", "ram_hit_rate", "evictions_gpu", "out_tok_per_s", "cost_usd")} for r in f_rows])

    tr = trace_summary(a.worker, marks, a) if a.worker else None
    if tr:
        json.dump(tr, open(out / "trace_summary.json", "w"), indent=1)

    cols = ["phase", "domains", "threads", "prompts", "jmeter_errors", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "out_tok_per_s", "ttft_p50_s", "itl_p50_ms",
            "gpu_hit_rate", "ram_hit_rate", "s3_gets", "s3_mean_ms", "h2d_mean_ms", "evictions_gpu", "torch_allocated_mib", "cost_usd", "usd_per_million_output_tokens"]
    rep = ["# Expert-cache campaign report", "", f"campaign: `{camp}`  ·  mode at end: {rows[-1].get('mode') if rows else '?'}", "",
           "JMeter latency = whole-response time of non-streaming requests. TTFT / ITL columns come from the streaming probe only.", "",
           "## Phases", md_table(rows, cols), ""]
    if ov:
        rep += ["## Cross-domain expert overlap (token-to-expert assignments)", md_table(ov, list(ov[0])), ""]
    if ret:
        rep += ["## Experiment D: retention", "```", json.dumps(ret, indent=1), "```", ""]
    if f_rows:
        rep += ["## Experiment F: preload arms", md_table(f_rows, ["phase", "arm", "preloaded", "preload_s3_gets", "lat_p50_ms", "lat_p95_ms", "s3_gets", "gpu_hit_rate", "ram_hit_rate"]), ""]
    (out / "REPORT.md").write_text("\n".join(rep))
    print(f"wrote {out}/ phases.csv, REPORT.md" + (", s3_latency_by_phase.csv" if a.worker else "") + (", trace_summary.json" if tr else ""))


if __name__ == "__main__":
    main()
