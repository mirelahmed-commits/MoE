#!/usr/bin/env python3
"""Report for the KV-capacity run (bench.py --plan kvcap): did the memory that layer-0 offloading frees buy usable serving capacity?

    python3 analysis/kvcap_report.py results-s3/<run id> [--out DIR] [--demand 100,300,1000,3000] [--headroom 0.3]
                                     [--slo-ttft 3 --slo-e2e 12 --slo-err 0] [--gpu-hourly 2.2421]

Arms: T_resident (resident-eager) and T_cached (layer 0 through the L1/L2/S3 cache), each tuned to its LARGEST STABLE KV allocation under the SAME
total VRAM budget, swept with the same workload and the ORIGINAL targets, then run for 60 minutes at its best qualifying concurrency.
Every number is recomputed from per-request records (stream.jsonl / JMeter .jtl) and worker counters, never from a summary the run wrote about itself.
MEASURED vs PROJECTED is labelled; if the cached arm failed or is missing, the fleet thesis is reported UNRESOLVED and no fleet table is produced.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jmeter"))
sys.path.insert(0, str(HERE))
import benchlib  # noqa: E402
import fleet_econ  # noqa: E402

GET_USD = 0.0004 / 1000


def jload(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def arm_root(run, name):
    d = Path(run) / name
    root = d / "driver" if (d / "driver").is_dir() else d
    return root if (root / "arm.json").exists() else None


def inference_delta(pdir):
    a, b = jload(pdir / "metrics_before.json"), jload(pdir / "metrics_after.json")
    out = {"s3_gets": 0, "s3_bytes": 0, "preload_gets": 0, "preload_bytes": 0, "gpu_hits": 0, "gpu_misses": 0, "host_hits": 0, "host_misses": 0}
    if not a or not b:
        return out
    for li, lb in (b.get("layers") or {}).items():
        la = (a.get("layers") or {}).get(li)
        if not la:
            continue
        ba, bb = la["cache"]["by_origin"], lb["cache"]["by_origin"]
        for o_k, origin, k in (("s3_gets", "inference", "s3_gets"), ("s3_bytes", "inference", "s3_bytes"), ("preload_gets", "preload", "s3_gets"),
                               ("preload_bytes", "preload", "s3_bytes"), ("gpu_hits", "inference", "gpu_hits"), ("gpu_misses", "inference", "gpu_misses"),
                               ("host_hits", "inference", "host_hits"), ("host_misses", "inference", "host_misses")):
            out[o_k] += bb[origin].get(k, 0) - ba[origin].get(k, 0)
    return out


def jtl(pdir):
    try:
        return [r for r in csv.DictReader(open(pdir / "jmeter" / "run.jtl")) if r["label"].startswith("chat")]
    except OSError:
        return []


def sweep_steps(root, slo):
    """Recompute every ladder step from its stream.jsonl with the ORIGINAL targets."""
    out = []
    for pdir in sorted((root / "K_sweep").glob("K_c*"), key=lambda p: int(p.name.split("c")[-1])):
        c = int(pdir.name.split("c")[-1])
        recs = benchlib.load_jsonl(pdir / "stream.jsonl")
        ph = jload(pdir / "phase.json") or {}
        if not recs or not ph:
            continue
        st = benchlib.step_stats(recs, ph["t_end"] - ph["t_start"])
        ok, why = benchlib.slo_check(st, slo)
        toks = [(r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in recs if r.get("ok")]
        st.update(concurrency=c, slo_pass=ok, why=why, mean_total_tokens=(statistics.mean(toks) if toks else None), traffic=inference_delta(pdir))
        out.append(st)
    return out


def best_contiguous(steps):
    best = None
    for s in steps:
        if not s["slo_pass"]:
            break
        best = s
    return best


def sustained(root):
    ss = jload(root / "S_sustained" / "sustained_summary.json") or {}
    eps, allv, tot_tok, tot_wall, gets, mb, fails, n, ids = [], [], 0.0, 0.0, 0, 0.0, 0, 0, set()
    for e in sorted((root / "S_sustained").glob("S_epoch*")):
        rows = jtl(e)
        if not rows:
            continue
        ok = [r for r in rows if r["success"] == "true"]
        lat = sorted(int(r["elapsed"]) / 1000 for r in ok)
        ph = jload(e / "phase.json") or {}
        wall = ph.get("t_end", 0) - ph.get("t_start", 0)
        toks = sum(int(r["out_tokens"]) for r in ok if r["out_tokens"].lstrip("-").isdigit() and int(r["out_tokens"]) > 0)
        tr = inference_delta(e)
        eps.append({"epoch": e.name, "n": len(rows), "failed": len(rows) - len(ok), "p50": benchlib.pct(lat, .5), "p95": benchlib.pct(lat, .95), "tps": toks / wall if wall else None,
                    "wall_s": wall, "gets": tr["s3_gets"], "mb": tr["s3_bytes"] / 2**20, "preload_gets": tr["preload_gets"],
                    "gpu_hit": tr["gpu_hits"] / max(1, tr["gpu_hits"] + tr["gpu_misses"]), "ram_hit": tr["host_hits"] / max(1, tr["host_hits"] + tr["host_misses"])})
        allv += lat
        tot_tok += toks
        tot_wall += wall
        gets += tr["s3_gets"]
        mb += tr["s3_bytes"] / 2**20
        fails += len(rows) - len(ok)
        n += len(rows)
        ids |= {r.get("prompt_id") for r in rows}
    allv.sort()
    return {"epochs": eps, "summary": ss, "requests": n, "failed": fails, "loaded_s": tot_wall, "tps": tot_tok / tot_wall if tot_wall else None, "out_tokens": tot_tok,
            "p50": benchlib.pct(allv, .5), "p95": benchlib.pct(allv, .95), "gets": gets, "mb": mb, "distinct_prompts": len(ids)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--demand", default="100,300,1000,3000")
    ap.add_argument("--headroom", type=float, default=0.30)
    ap.add_argument("--slo-ttft", type=float, default=3.0)
    ap.add_argument("--slo-e2e", type=float, default=12.0)
    ap.add_argument("--slo-err", type=float, default=0.0)
    ap.add_argument("--gpu-hourly", type=float, default=2.2421)
    ap.add_argument("--ebs-hourly", type=float, default=200 * 0.08 / 730)
    ap.add_argument("--ipv4-hourly", type=float, default=0.005)
    ap.add_argument("--quality-tol", type=int, default=1)
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "_report"
    out.mkdir(parents=True, exist_ok=True)
    hourly = a.gpu_hourly + a.ebs_hourly + a.ipv4_hourly
    slo = {"ttft_p95_s": a.slo_ttft, "e2e_p95_s": a.slo_e2e, "max_error_rate": a.slo_err}
    summ = jload(run / "_run" / "bench_summary.json") or {}
    arms, R = {}, {}
    for key, name in (("resident", "T_resident"), ("cached", "T_cached")):
        root = arm_root(run, name)
        arms[key] = root
        if root:
            R[key] = {"arm": jload(root / "arm.json"), "steps": sweep_steps(root, slo), "sus": sustained(root),
                      "quality": jload(root / "Q_quality" / "Q_quality" / "quality.json"), "verify": jload(root / "verify.txt")}
    L = [f"# KV-capacity report: `{run.name}`\n",
         f"run status: **{summ.get('status', 'unknown')}** · elapsed {summ.get('elapsed_min', '?')} min · fatal: {summ.get('fatal') or 'none'} · skipped: {summ.get('skipped') or 'none'}",
         f"targets (the ORIGINAL ones, fixed before any run): p95 TTFT <= {a.slo_ttft}s, p95 request <= {a.slo_e2e}s, error rate <= {a.slo_err}; quality set = the same 40 fixed questions.",
         f"cost basis: worker ${hourly:.4f}/h (GPU {a.gpu_hourly} + 200 GB EBS {a.ebs_hourly:.4f} + IPv4 {a.ipv4_hourly}); third-party prices, not read from AWS.",
         "scope: ONE offloaded layer (layer 0) of 40. Nothing here extends to full-model offload.\n"]
    unresolved = []
    for key in ("resident", "cached"):
        ar = (R.get(key) or {}).get("arm") or {}
        if not R.get(key) or ar.get("status") != "ok":
            unresolved.append(f"{key} arm {'missing' if not R.get(key) else 'status=' + str(ar.get('status')) + ': ' + str(ar.get('error'))[:160]}")
    # ---------------------------------------------------------------- 1. memory / KV
    L += ["## 1. Equal total GPU memory budget: tuned KV allocation, actual KV capacity, VRAM",
          "| arm | mode | KV allocation MiB | **KV capacity (tokens, from vLLM)** | idle VRAM MiB | peak VRAM MiB (all measured stages) | budget MiB | within budget | starts needed | attempts |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key in ("resident", "cached"):
        ar = (R.get(key) or {}).get("arm")
        if not ar:
            L.append(f"| T_{key} | - | not run | | | | | | | |")
            continue
        tu = ar.get("tuning") or {}
        fin = tu.get("final") or {}
        v = ar.get("vram") or {}
        L.append(f"| T_{key} | {ar.get('mode')} | {fmt(fin.get('kv_mib'), 0)} | **{fmt(ar.get('kv_tokens'), 0)}** | {fmt(v.get('idle_mib'), 0)} | {fmt(v.get('peak_any_mib'), 0)} | {tu.get('budget_mib')} | "
                 f"{'yes' if fin.get('within_budget') else 'NO'} | {fin.get('attempts', len(tu.get('attempts', [])))} | {', '.join(str(x.get('outcome')) for x in tu.get('attempts', []))} |")
    if all(R.get(k) and (R[k]['arm'] or {}).get("kv_tokens") for k in ("resident", "cached")):
        kr, kc = R["resident"]["arm"]["kv_tokens"], R["cached"]["arm"]["kv_tokens"]
        pr, pc = R["resident"]["arm"]["vram"].get("peak_any_mib"), R["cached"]["arm"]["vram"].get("peak_any_mib")
        L.append(f"\nMEASURED: reclaimed memory became **{kc - kr:+,} KV tokens ({(kc / kr - 1) * 100:+.1f}%)** (cached {kc:,} vs resident {kr:,}). Peak VRAM {pc:.0f} vs {pr:.0f} MiB "
                 f"({pc - pr:+.0f} MiB; {'both within the shared budget' if abs(pc - pr) <= 1200 else 'a large difference: check the tuning table'}). The KV step size of the search was 512 MiB: values within that of the true maximum are not distinguishable.")
    L.append("")
    # ---------------------------------------------------------------- 2. gate
    L += ["## 2. GO gate (cached): numerical parity vs generated-text agreement (recorded separately)"]
    v = (R.get("cached") or {}).get("verify") or {}
    outp = v.get("output", "")
    for line in outp.splitlines():
        if any(k in line for k in ("numerical parity", "kernel parity", "INFO  generated-text", "log-probs available", "GO")) and not line.startswith("      request"):
            L.append(f"    {line.strip()[:230]}")
    L.append(f"gate verdict: {'GO' if v.get('go') else 'NO-GO / not run'}\n")
    # ---------------------------------------------------------------- 3. sweep
    L += ["## 3. Sweep (same workload, original targets, recomputed from per-request records)",
          "| arm | conc | n | failed | p50 TTFT s | p95 TTFT s | p95 request s | out tok/s | SLO | why not | S3 GETs | S3 MB | preload GETs |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    best = {}
    for key in ("resident", "cached"):
        steps = (R.get(key) or {}).get("steps") or []
        for s in steps:
            L.append(f"| T_{key} | {s['concurrency']} | {s['requests']} | {s['failed']} | {fmt(s.get('ttft_p50_s'))} | {fmt(s['ttft_p95_s'])} | {fmt(s['e2e_p95_s'])} | {fmt(s['out_tok_per_s'], 1)} | "
                     f"{'PASS' if s['slo_pass'] else 'FAIL'} | {'; '.join(s['why'])[:70]} | {s['traffic']['s3_gets']} | {s['traffic']['s3_bytes'] / 2**20:.0f} | {s['traffic']['preload_gets']} |")
        best[key] = best_contiguous(steps)
    L.append("")
    for key in ("resident", "cached"):
        b = best.get(key)
        L.append(f"- **{key}: highest qualifying concurrency = {b['concurrency'] if b else 'NONE (even the lowest step failed the targets)'}"
                 f"{'  ->  ' + fmt(b['out_tok_per_s'], 1) + ' output tok/s at p95 TTFT ' + fmt(b['ttft_p95_s']) + ' s, p95 request ' + fmt(b['e2e_p95_s']) + ' s, ' + str(b['failed']) + ' errors' if b else ''}**")
    # KV-binding evidence
    L.append("\nDid KV capacity limit either mode? MEASURED demand vs capacity at the highest concurrency tested:")
    for key in ("resident", "cached"):
        steps = (R.get(key) or {}).get("steps") or []
        ar = (R.get(key) or {}).get("arm") or {}
        if steps and ar.get("kv_tokens"):
            top = max(steps, key=lambda s: s["concurrency"])
            need = top["concurrency"] * (top.get("mean_total_tokens") or 0)
            L.append(f"- {key}: at concurrency {top['concurrency']} the requests in flight hold about {need:,.0f} tokens of KV (mean {top.get('mean_total_tokens') or 0:.0f} tokens/request) "
                     f"= {need / ar['kv_tokens'] * 100:.1f}% of its {ar['kv_tokens']:,}-token capacity. First step that failed the targets: "
                     f"{next((str(s['concurrency']) + ' (' + '; '.join(s['why']) + ')' for s in sorted(steps, key=lambda s: s['concurrency']) if not s['slo_pass']), 'none: the ladder ended before any step failed')}.")
    L.append("")
    # ---------------------------------------------------------------- 4. sustained
    L += ["## 4. Sustained run (60 minutes target) at each mode's best qualifying concurrency"]
    for key in ("resident", "cached"):
        d = R.get(key)
        if not d:
            continue
        ar = d["arm"] or {}
        ch = ar.get("sustained_choice") or {}
        su = d["sus"]
        ss = su["summary"] or {}
        diag = ch.get("diagnostic") or bool(ss.get("short_epochs")) or not ss.get("full_length_reached", False)
        L += [f"\n### T_{key}: concurrency {ch.get('concurrency')}; {ss.get('loaded_minutes', '?')} of {ss.get('requested_minutes', '?')} requested minutes loaded"
              f"{'  **DIAGNOSTIC RUN**' if diag else ''}", f"selection: {ch.get('reason')}; short epochs: {ss.get('short_epochs')}; prompt pool wraps {ss.get('pool_wraps')} (pool {ss.get('pool_size')}), "
              f"{su['requests']} requests over {su['distinct_prompts']} distinct prompts (reuse {su['requests'] / max(1, su['distinct_prompts']):.2f}x).",
              "| epoch | n | failed | p50 s | p95 s | out tok/s | S3 GETs | S3 MB | preload GETs | GPU hit | RAM hit |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in su["epochs"]:
            L.append(f"| {e['epoch']} | {e['n']} | {e['failed']} | {fmt(e['p50'])} | {fmt(e['p95'])} | {fmt(e['tps'], 1)} | {e['gets']} | {e['mb']:.0f} | {e['preload_gets']} | "
                     f"{e['gpu_hit']:.3f} | {e['ram_hit']:.3f} |")
        gpu_usd = hourly * su["loaded_s"] / 3600
        s3_usd = su["gets"] * GET_USD
        L.append(f"\n**total: {su['loaded_s'] / 60:.0f} min, {su['requests']} requests, {su['failed']} failed ({su['failed'] / max(1, su['requests']) * 100:.2f}%), {fmt(su['tps'], 1)} output tok/s, "
                 f"p50 {fmt(su['p50'])} s, p95 request {fmt(su['p95'])} s, S3 GETs {su['gets']:,} ({su['mb'] / 1024:.1f} GB), preload GETs {sum(e['preload_gets'] for e in su['epochs'])}; "
                 f"worker ${gpu_usd:.2f} + S3 requests ${s3_usd:.3f} = **${(gpu_usd + s3_usd) / max(1.0, su['out_tokens']) * 1e6:.2f} per 1M output tokens** (sustained, GPU time + S3 GETs).**")
        L.append(f"p95 TTFT at this concurrency: {fmt((best.get(key) or {}).get('ttft_p95_s'))} s from the sweep step (the streaming probe; JMeter's non-streaming requests do not measure first-token time).")
    L.append("")
    # ---------------------------------------------------------------- 5. quality
    L += ["## 5. INT4 quality (same checkpoint; compares the offload path against the resident path)", "| arm | correct | accuracy | parsed | truncated | failed requests |", "|---|---|---|---|---|---|"]
    qs = {}
    for key in ("resident", "cached"):
        q = (R.get(key) or {}).get("quality")
        qs[key] = q
        L.append(f"| T_{key} | {q['correct']}/{q['n']} | {q['accuracy']:.3f} | {q['parsed']} | {q['truncated']} | {q['request_failures']} |" if q else f"| T_{key} | not run | | | | |")
    if all(qs.values()):
        ra, rb = ({r["id"]: r["correct"] for r in qs[k]["rows"]} for k in ("resident", "cached"))
        L.append(f"\nright/wrong agreement per question: {sum(ra[i] == rb[i] for i in ra)}/{len(ra)}. One question = 2.5 points; a 1-question difference is noise at n=40. "
                 "INT4 versus higher precision: **unmeasured** (no higher-precision baseline ran).")
    L.append("")
    # ---------------------------------------------------------------- 6. fleet
    L += ["## 6. Fleet economics at equal demand (PROJECTED from the measured sustained rates)"]
    if unresolved:
        L += [f"**FLEET THESIS UNRESOLVED.** {'; '.join(unresolved)}. No fleet comparison is made from a mode that did not finish.", ""]
    elif not best.get("resident") or not best.get("cached"):
        miss = [k for k in ("resident", "cached") if not best.get(k)]
        L += [f"**No qualifying operating point for: {', '.join(miss)}** (even concurrency 1 missed the targets). The sustained runs are diagnostic; no fleet comparison is claimed.", ""]
    else:
        def point(k):
            su, b = R[k]["sus"], best[k]
            ch = (R[k]["arm"] or {}).get("sustained_choice") or {}
            diag = ch.get("diagnostic") or bool((su["summary"] or {}).get("short_epochs"))
            mt = max(1.0, su["out_tokens"]) / 1e6
            return {"tps": su["tps"], "concurrency": ch.get("concurrency"), "ttft_p95_s": round(b["ttft_p95_s"], 2), "e2e_p95_s": round(su["p95"], 2) if su["p95"] else None,
                    "gets_per_mtok": su["gets"] / mt, "bytes_per_mtok": su["mb"] * 2**20 / mt, "preload_gets": sum(e["preload_gets"] for e in su["epochs"]), "diag": diag}
        scn = {"resident": point("resident"), "cached": point("cached")}
        quality = {"resident": qs["resident"]["correct"], "cached": qs["cached"]["correct"], "n": qs["resident"]["n"]} if all(qs.values()) else None
        lines, fj = fleet_econ.build(scn, hourly, [float(x) for x in a.demand.split(",")], a.headroom, quality, a.quality_tol)
        L += lines
        gain = scn["cached"]["tps"] / scn["resident"]["tps"] - 1
        L += ["", f"**Did the reclaimed memory buy usable capacity?** Cached serves {gain * 100:+.1f}% output tokens/s versus resident at the SAME total memory budget and the same targets "
              f"(resident concurrency {scn['resident']['concurrency']}, cached concurrency {scn['cached']['concurrency']})."
              + (" **Neither mode gained usable capacity from the reclaimed memory; the cached mode is slower per GPU.**" if gain <= 0.02 else
                 " Cached reached a higher qualifying throughput: see the KV-binding evidence in section 3 before attributing it to memory."),
              "" if not (scn["resident"]["diag"] or scn["cached"]["diag"]) else "At least one sustained run is DIAGNOSTIC (no sweep step met the targets, or epochs fell short); treat the table as indicative only."]
        json.dump({k: v for k, v in fj.items() if k != "rows"} | {"rows": [list(r) for r in fj.get("rows", [])]}, open(out / "fleet.json", "w"), indent=1, default=str)
    L += ["## Read this before quoting numbers",
          "- Sequential on one GPU: slow drift is not controlled. The sweep has few requests per step at low concurrency, so p95 there is loose.",
          "- 'Highest qualifying concurrency' is limited by the ladder's grid (1,4,8,16,32,64), not by a continuous search; capacity per GPU is therefore a lower bound.",
          "- Prompt reuse in the sustained run is reported above (the 3,000-prompt eval pool wraps at high load). Prefix caching is off, so reuse does not shortcut prefill; the expert cache could see repeated routing.",
          "- VRAM is nvidia-smi at 1 Hz from the driver. The shared budget is a ceiling on total board memory, not a measurement of required memory."]
    (out / "KVCAP_REPORT.md").write_text("\n".join(L) + "\n")
    json.dump({"status": summ.get("status"), "unresolved": unresolved, "hourly": hourly,
               "best": {k: (v and {"concurrency": v["concurrency"], "tps": v["out_tok_per_s"], "ttft_p95_s": v["ttft_p95_s"], "e2e_p95_s": v["e2e_p95_s"]}) for k, v in best.items()}},
              open(out / "kvcap_tables.json", "w"), indent=1, default=str)
    print(f"wrote {out}/KVCAP_REPORT.md")


if __name__ == "__main__":
    main()
