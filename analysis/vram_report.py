#!/usr/bin/env python3
"""Comparison report for the VRAM-to-compute pilot (bench.py --plan vram). Reads one results directory pulled from S3.

    python3 analysis/vram_report.py RESULTS_DIR [--gpu-hourly 2.2421 --ebs-hourly 0.0219 --ipv4-hourly 0.005] [--headroom 0.3] [--hours-month 730]

Writes RESULTS_DIR/_report/VRAM_REPORT.md and VRAM_COMPARE.json. Section 'Measured' contains only numbers read from saved per-request records / counters of the
single physical GPU. Section 'Projection' is arithmetic on those numbers (fleet size and monthly cost) and is labelled as such.
Qualifying = highest ladder rung such that it and every lower rung met p95 TTFT <= 3 s, p95 inter-token <= 150 ms and zero errors/timeouts.
Qualifying output tokens/s = output tokens of that rung's requests / rung seconds (all of them finished OK, so offered == served at that rung).
"""
import argparse
import json
import math
from pathlib import Path


def load(p):
    return json.load(open(p))


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gpu-hourly", type=float, default=2.2421)
    ap.add_argument("--ebs-hourly", type=float, default=0.0219)
    ap.add_argument("--ipv4-hourly", type=float, default=0.005)
    ap.add_argument("--headroom", type=float, default=0.3)
    ap.add_argument("--hours-month", type=float, default=730)
    ap.add_argument("--shard-gb", type=float, default=17.3)
    a = ap.parse_args()
    run = Path(a.run)
    S = load(run / "_run" / "bench_summary.json")
    arms = {x["id"]: x for x in S["arms"]}
    wl = S.get("workload") or {}
    hourly = a.gpu_hourly + a.ebs_hourly + a.ipv4_hourly
    storage_month = a.shard_gb * 0.023                          # one shard copy per fleet (S3 standard)
    out = {"run": S.get("run_id"), "status": S.get("status"), "workload": wl, "proof": S.get("proof"), "arms": {}, "worker_usd_per_hour": round(hourly, 4)}
    L = [f"# VRAM-to-compute pilot report: `{S.get('run_id')}`", "", f"run status **{S.get('status')}**, elapsed {S.get('elapsed_min')} min. Prices are third-party/AWS list figures, not a bill. "
         f"Worker ${hourly:.4f}/h (GPU {a.gpu_hourly} + EBS {a.ebs_hourly} + IPv4 {a.ipv4_hourly}).", ""]
    L += ["## 1. Workload and the memory-bound proof", "",
          f"Workload: mix `{wl.get('mix')}` (prompts about 8-31k tokens, mean about 14k), seeded Poisson arrivals, ladder {wl.get('ladder_req_per_s')} req/s x {wl.get('rung_s')} s per rung, "
          f"identical corpus and schedule in every arm. KV budget: tight {wl.get('kv_tight_mib')} MiB (about {wl.get('kv_tight_tokens_est'):,} tokens), big {wl.get('kv_big_mib')} MiB.", ""] if wl else []
    proof = S.get("proof") or {}
    L += [f"Proof gate: **{'PROVEN' if proof.get('proven') else 'NOT PROVEN'}**. Evidence: `{json.dumps({k: v for k, v in proof.items() if k != 'proven'})[:900]}`", ""]

    def qual(arm):
        q = (arm or {}).get("qualifying")
        return q

    L += ["## 2. Measured, single physical GPU", "",
          "| arm | slots | KV MiB | KV tokens | idle VRAM MiB | peak VRAM MiB | qualifying rung (req/s) | qualifying out tok/s | p95 TTFT s | p95 ITL ms | first failing rung: why | quality short / needle | status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for aid in ("R_big", "R_tight", "O224_fixed", "O224_use", "O192_fixed", "O192_use"):
        x = arms.get(aid)
        if not x:
            sk = [s for s in S.get("skipped", []) if s.get("arm") == aid]
            L.append(f"| {aid} | | | | | | | | | | not run ({sk[0]['reason'] if sk else 'never reached'}) | | skipped |")
            continue
        rows = x.get("B_rungs") or []
        q = qual(x)
        qr = next((r for r in rows if q and r["rung"] == q["rung"]), None)
        ff = next((r for r in rows if not r["meets_targets"]), None)
        why = "-"
        if ff:
            bits = []
            if (ff.get("ttft_p95") or 0) > 3.0:
                bits.append(f"TTFT {ff['ttft_p95']:.1f}s")
            if (ff.get("itl_p95") or 0) > 150:
                bits.append(f"ITL {ff['itl_p95']:.0f}ms")
            if ff.get("failed") or ff.get("timeouts"):
                bits.append(f"{ff.get('failed')} failed/{ff.get('timeouts')} timeouts")
            why = f"{ff.get('nominal_rate')}/s: " + ", ".join(bits) + f"; KV use {fmt(ff.get('kv_usage_max'))}, queue {fmt(ff.get('waiting_max'))}"
        qs = x.get("quality") or {}
        quality = f"{(qs.get('short') or {}).get('correct')}/{(qs.get('short') or {}).get('n')} / {(qs.get('needle') or {}).get('correct')}/{(qs.get('needle') or {}).get('n')}"
        v = x.get("vram") or {}
        kvt = x.get("kv_tokens")
        L.append(f"| {aid} | {x.get('slots', 256)} | {x['restart'].get('kv_mib')} | {fmt(kvt)} | {fmt(x.get('idle_vram_mib'), 0)} | {fmt(v.get('peak_any_mib'), 0)} | "
                 f"{q['offered_req_per_s'] if q else 'none'} | {fmt(q['out_tok_per_s']) if q else 0} | {fmt(qr['ttft_p95']) if qr else '-'} | {fmt(qr['itl_p95'], 0) if qr else '-'} | {why} | {quality} | {x.get('status')} |")
        out["arms"][aid] = {"slots": x.get("slots", 256), "kv_mib": x["restart"].get("kv_mib"), "kv_tokens": kvt, "idle_vram_mib": x.get("idle_vram_mib"), "peak_vram_mib": v.get("peak_any_mib"),
                            "qualifying": q, "qualifying_row": {k: qr.get(k) for k in ("ttft_p95", "itl_p95", "kv_usage_max", "waiting_max")} if qr else None,
                            "rungs": [{k: r.get(k) for k in ("nominal_rate", "offered_req_per_s", "scheduled", "ok", "failed", "timeouts", "out_tok_per_s", "ttft_p95", "itl_p95", "kv_usage_max", "waiting_max", "meets_targets")} for r in rows],
                            "quality": qs, "reclaimed_mib_measured": x.get("reclaimed_mib_measured"), "budget_note": x.get("budget_note")}
    L.append("")
    # copies and waits for offload arms
    L += ["### Offload copies and waits (the ladder window; GPU->host write-backs and S3 reads must be zero)", "",
          "| arm | prefill misses | decode misses | host->GPU MiB | copy GPU s (pre/dec) | compute wait s (pre/dec) | write-backs | S3 GETs |", "|---|---|---|---|---|---|---|---|"]
    for aid, x in arms.items():
        pt = (x.get("phase_totals") or {}).get("B_kv")
        if not pt:
            continue
        ph, tt = pt["phases"], pt["totals"]
        L.append(f"| {aid} | {ph['prefill']['gpu_misses']:,} | {ph['decode']['gpu_misses']:,} | {tt['h2d_bytes'] / 2**20:,.0f} | {ph['prefill']['h2d_gpu_seconds']:.1f} / {ph['decode']['h2d_gpu_seconds']:.1f} | "
                 f"{ph['prefill']['gpu_wait_seconds']:.1f} / {ph['decode']['gpu_wait_seconds']:.1f} | {tt['d2h_copies']} | {tt['s3_gets']} |")
    L.append("")
    L += ["### Per-rung detail (same arrivals in every arm; `meets` = p95 TTFT <= 3 s and p95 ITL <= 150 ms and zero errors)", "",
          "| arm | rung req/s | ok/sched | failed+timeouts | out tok/s delivered | p95 TTFT s | p95 ITL ms | KV use max | queue max | meets |", "|---|---|---|---|---|---|---|---|---|---|"]
    for aid in ("R_tight", "R_big", "O224_fixed", "O224_use", "O192_fixed", "O192_use"):
        for rr in (arms.get(aid) or {}).get("B_rungs") or []:
            L.append(f"| {aid} | {rr.get('nominal_rate')} | {rr.get('ok')}/{rr.get('scheduled')} | {rr.get('failed')}+{rr.get('timeouts')} | {fmt(rr.get('out_tok_per_s'))} | "
                     f"{fmt(rr.get('ttft_p95'))} | {fmt(rr.get('itl_p95'), 0)} | {fmt(rr.get('kv_usage_max'))} | {fmt(rr.get('waiting_max'), 0)} | {'yes' if rr.get('meets_targets') else 'no'} |")
    L.append("")
    # memory
    rt = arms.get("R_tight")
    L += ["### Memory: reclaimed VRAM and what it enabled", ""]
    for S_ in (224, 192):
        f, u = arms.get(f"O{S_}_fixed"), arms.get(f"O{S_}_use")
        if not (rt and f and rt.get('idle_vram_mib') and f.get('idle_vram_mib')):
            continue
        rec = (rt["idle_vram_mib"] - rt["restart"]["kv_mib"]) - (f["idle_vram_mib"] - f["restart"]["kv_mib"]) if rt.get("idle_vram_mib") and f.get("idle_vram_mib") else None
        line = f"- {S_} slots: non-KV VRAM reclaimed **{fmt(rec, 0)} MiB** (resident non-KV {fmt(rt['idle_vram_mib'] - rt['restart']['kv_mib'], 0)} MiB vs offload {fmt(f['idle_vram_mib'] - f['restart']['kv_mib'], 0)} MiB)."
        if u and u.get('idle_vram_mib'):
            over = u["idle_vram_mib"] - rt["idle_vram_mib"]
            line += (f" Used as KV: {rt['restart']['kv_mib']} -> {u['restart']['kv_mib']} MiB ({fmt(u.get('kv_tokens'))} vs {fmt(rt.get('kv_tokens'))} tokens); total idle VRAM vs the resident budget **{over:+,.0f} MiB**"
                     f" ({'within' if over <= 256 else 'ABOVE'} a 256 MiB tolerance).")
        L.append(line)
    L.append("")
    # business
    resident = [(i, qual(arms[i])) for i in ("R_big", "R_tight") if i in arms and qual(arms[i])]
    off = [(i, qual(arms[i])) for i in arms if i.startswith("O") and qual(arms[i])]
    best_r = max(resident, key=lambda t: t[1]["out_tok_per_s"]) if resident else None
    best_o = max(off, key=lambda t: t[1]["out_tok_per_s"]) if off else None
    L += ["## 3. The business number (measured, one GPU)", ""]

    def cost(tps):
        return hourly / (tps * 3600) * 1e6 if tps else None
    if best_r:
        L.append(f"- Best resident measured: **{best_r[0]}**, {fmt(best_r[1]['out_tok_per_s'])} qualifying output tok/s at {best_r[1]['offered_req_per_s']} req/s -> **${fmt(cost(best_r[1]['out_tok_per_s']))} per 1M output tokens** (GPU time, EBS, IPv4).")
    if best_o:
        L.append(f"- Best offload measured: **{best_o[0]}**, {fmt(best_o[1]['out_tok_per_s'])} qualifying output tok/s at {best_o[1]['offered_req_per_s']} req/s -> **${fmt(cost(best_o[1]['out_tok_per_s']))} per 1M output tokens**.")
    else:
        L.append("- No offload arm qualified on any rung (or none ran): offload qualifying throughput is 0 in the tested configuration.")
    L.append(f"- Offload extras are not zero but tiny: host RAM is inside the same instance price; shard storage {a.shard_gb} GB x $0.023 = ${storage_month:.2f}/month per fleet; fill = 10,240 S3 GETs = about $0.004 per server start; same-region transfer is free.")
    L.append(f"- Resident-vs-resident: R_big vs R_tight shows what KV memory is worth in this workload: {fmt((qual(arms.get('R_big')) or {}).get('out_tok_per_s'))} vs {fmt((qual(arms.get('R_tight')) or {}).get('out_tok_per_s'))} tok/s.")
    L.append("")
    # projection
    L += ["## 4. Projection (arithmetic on the measured numbers; not measured)", ""]
    proj = {}
    if best_r:
        demand = 100 * best_r[1]["out_tok_per_s"]
        L.append(f"Demand = what 100 GPUs of the best resident design serve at its qualifying rate = {demand:,.0f} output tok/s; headroom {a.headroom:.0%}; {a.hours_month:.0f} h/month; shard storage once per fleet.")
        L += ["", "| design | qualifying tok/s per GPU | GPUs needed | monthly USD |", "|---|---|---|---|"]
        for name, q in [(f"resident ({best_r[0]})", best_r[1])] + ([(f"offload ({best_o[0]})", best_o[1])] if best_o else []):
            g = math.ceil(demand * (1 + a.headroom) / q["out_tok_per_s"])
            monthly = g * hourly * a.hours_month + storage_month
            proj[name] = {"gpus": g, "monthly_usd": round(monthly)}
            L.append(f"| {name} | {fmt(q['out_tok_per_s'])} | {g} | {monthly:,.0f} |")
        if not best_o:
            L.append("| offload | 0 qualifying | not servable at the targets | - |")
    out["projection"] = proj
    L.append("")
    # verdict
    qr_ = best_r[1]["out_tok_per_s"] if best_r else None
    qo_ = best_o[1]["out_tok_per_s"] if best_o else 0
    if not proof.get("proven") and not any(i.startswith("O") for i in arms):
        verdict = "INCONCLUSIVE: the workload was not shown to be memory-bound, so no offload arm was run. Blocker: " + str(proof.get("why") or "see section 1")
    elif not best_r:
        verdict = "INCONCLUSIVE: no resident arm qualified on any rung."
    elif qo_ > qr_:
        verdict = f"LOWER COST DEMONSTRATED: {best_o[0]} qualified at {qo_:.2f} output tok/s vs {qr_:.2f} for {best_r[0]} on the same GPU (${cost(qo_):.2f} vs ${cost(qr_):.2f} per 1M tokens). Single run per arm; see caveats."
    elif any(i.startswith("O") for i in arms):
        verdict = (f"NO LOWER COST IN THE TESTED CONFIGURATION: best offload ({best_o[0] if best_o else 'none qualified'}) {qo_:.2f} vs best resident ({best_r[0]}) {qr_:.2f} qualifying output tok/s on the same GPU.")
    else:
        verdict = "INCONCLUSIVE: no offload arm completed."
    out["verdict"] = verdict
    L += ["## 5. Verdict", "", f"**{verdict}**", "", "## 6. Caveats", "",
          "- One run per arm, one GPU, rung windows of a few minutes: p95 over tens of requests is noisy; rungs are coarse (the qualifying rate is a lower bound on the grid).",
          "- Queue carry-over: a failing rung leaves requests that spill into the next rung; rungs after the first failure are not independent (qualifying stops at the first failure for that reason).",
          "- The tight-KV budget is a design choice (resident weights + a small KV). On the full 46 GB GPU the best resident setup (R_big) has 16 GiB of KV; offload cannot beat unconstrained resident because extra KV is not what limits it there.",
          "- A second replica was not an arm: two cached replicas need two pinned host stores (about 2 x 43 GiB container memory), which the 64 GiB host cannot hold.",
          "- Quality: 40 fixed questions plus 12 needle items per arm; one question is 2.5 points on the short set.",
          *(["- The resident arms R_big and R_tight were measured on an EARLIER instance of the same GPU type (run " + str((S.get("reused_resident") or {}).get("run_id")) + "), not in the same session as the offload arms: instance-to-instance variance is not controlled."] if S.get("reused_resident") else []),
          "- Real MIG was not used (not available); everything here is one process per arm on the whole L40S."]
    (run / "_report").mkdir(exist_ok=True)
    (run / "_report" / "VRAM_REPORT.md").write_text("\n".join(L) + "\n")
    json.dump(out, open(run / "_report" / "VRAM_COMPARE.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
