#!/usr/bin/env python3
"""Fleet economics for resident vs offloaded (layer-0 expert cache) serving. Imported by bench_report.py; also runnable on its own:

    python3 analysis/fleet_econ.py --resident-tps 48 --cached-tps 32 --cached-gets-per-mtok 21000 [--demand 100,300,1000,3000]

Everything printed is labelled MEASURED (read from the run's artifacts) or PROJECTED (arithmetic on stated assumptions). Nothing is
projected from a load the run did not actually test: capacity per GPU = the output tokens/s measured at the highest tested concurrency
that met the latency, error and quality targets, so it is a LOWER BOUND on what a GPU can carry (the ladder stops where it stops).

Method
  capacity_per_gpu   = measured output tok/s at the operating point (per mode, per workload scenario)
  GPUs               = ceil(demand * (1 + headroom) / capacity_per_gpu)            (demand = average output tok/s the service must carry)
  $ / 1M output tok  = worker $/h / (capacity * 3600) * 1e6   (+ S3 GET cost per 1M tokens, measured)     [fully loaded GPU]
  monthly cost       = GPUs * worker $/h * hours + S3 requests + S3 storage     (hours = 730)
  A GPU-COUNT REDUCTION is claimed only if the offloaded fleet is strictly smaller; otherwise the report says both need the same fleet
  (or that offloading needs MORE GPUs).
Not in the model (stated, not hidden): the 192 MiB host-RAM tier lives inside the instance's existing RAM (no extra instance); S3->EC2
same-region transfer is free; no NAT / VPC endpoint is used; the CPU JMeter driver is a test harness and is NOT part of production serving.
"""
import argparse
import math

HOURS = 730.0


def cost_per_mtok(hourly, tps, gets_per_mtok=0.0, get_usd_per_1000=0.0004):
    if not tps:
        return None
    return hourly / (tps * 3600) * 1e6 + gets_per_mtok / 1000 * get_usd_per_1000


def fleet(demand_tps, capacity_tps, headroom):
    return None if not capacity_tps else max(1, math.ceil(demand_tps * (1 + headroom) / capacity_tps))


def build(scn, hourly, demand_list, headroom, quality=None, quality_tol=1, get_usd_per_1000=0.0004, shard_gb=0.46, s3_gb_month=0.023):
    """scn = {"resident": {...}, "cached": {...}} each with tps, concurrency, gets_per_mtok, bytes_per_mtok, preload_gets, ttft_p95_s, e2e_p95_s, basis.
    quality = {"resident": n_correct, "cached": n_correct, "n": n} or None. Returns (markdown lines, summary dict)."""
    L, out = [], {}
    r, c = scn.get("resident"), scn.get("cached")
    if not r or not r.get("tps") or not c or not c.get("tps"):
        return ["_not computed: one of the two modes has no operating point that met the targets (see the ladders above)_"], {"computed": False}
    q_ok, q_note = True, "no quality result available (not gated)"
    if quality:
        diff = quality["resident"] - quality["cached"]
        q_ok = diff <= quality_tol
        q_note = (f"quality gate: cached {quality['cached']}/{quality['n']} vs resident {quality['resident']}/{quality['n']} correct; "
                  f"tolerance {quality_tol} question(s) -> {'PASS' if q_ok else 'FAIL: offloaded serving does not meet the quality target'}")
    ratio = c["tps"] / r["tps"]
    L += ["| | resident-eager | offloaded (layer 0, cached) |", "|---|---|---|",
          f"| operating point (MEASURED) | concurrency {r['concurrency']} | concurrency {c['concurrency']} |",
          f"| p95 TTFT / p95 request s (MEASURED) | {r.get('ttft_p95_s')} / {r.get('e2e_p95_s')} | {c.get('ttft_p95_s')} / {c.get('e2e_p95_s')} |",
          f"| sustained output tok/s per GPU (MEASURED) | {r['tps']:.1f} | {c['tps']:.1f}  ({ratio * 100:.0f}% of resident) |",
          f"| S3 GETs per 1M output tokens (MEASURED) | 0 | {c.get('gets_per_mtok', 0):,.0f} |",
          f"| S3 MB per 1M output tokens (MEASURED) | 0 | {c.get('bytes_per_mtok', 0) / 2**20:,.0f} |",
          f"| preload GETs in that run (MEASURED) | 0 | {c.get('preload_gets', 0)} |",
          f"| worker $/h (INPUT price, third-party) | {hourly:.3f} | {hourly:.3f} |"]
    cr, cc = cost_per_mtok(hourly, r["tps"]), cost_per_mtok(hourly, c["tps"], c.get("gets_per_mtok", 0), get_usd_per_1000)
    cc_gpu = cost_per_mtok(hourly, c["tps"])
    L += [f"| **$ per 1M output tokens, fully loaded GPU** (PROJECTED from the measured point) | **{cr:.2f}** | **{cc:.2f}**  (GPU {cc_gpu:.2f} + S3 GETs {cc - cc_gpu:.4f}) |", "",
          f"_{q_note}_", ""]
    out.update(computed=True, ratio=ratio, cost_resident=cr, cost_cached=cc, quality_ok=q_ok)
    L += [f"### Fleet size and monthly cost (PROJECTED; headroom {headroom * 100:.0f}%, {HOURS:.0f} h/month, demand = average output tok/s the service must carry)",
          "| demand tok/s | GPUs resident | GPUs offloaded | monthly resident $ | monthly offloaded $ | offloaded - resident $ | verdict |", "|---|---|---|---|---|---|---|"]
    rows = []
    for d in demand_list:
        gr, gc = fleet(d, r["tps"], headroom), fleet(d, c["tps"], headroom)
        toks_month = d * 3600 * HOURS
        s3_req = c.get("gets_per_mtok", 0) * toks_month / 1e6 / 1000 * get_usd_per_1000
        s3_store = shard_gb * s3_gb_month                       # one copy of the layer-0 shards per fleet, regardless of size
        mr = gr * hourly * HOURS
        mc = gc * hourly * HOURS + s3_req + s3_store
        if not q_ok:
            verdict = "offloaded fails the quality target: not eligible"
        elif gc < gr:
            verdict = f"offloaded needs {gr - gc} FEWER GPU(s)"
        elif gc == gr:
            verdict = "same fleet size: offloading adds S3 cost and saves nothing"
        else:
            verdict = f"offloaded needs {gc - gr} MORE GPU(s)"
        rows.append((d, gr, gc, mr, mc, verdict))
        L.append(f"| {d:g} | {gr} | {gc} | {mr:,.0f} | {mc:,.0f} | {mc - mr:+,.0f} | {verdict} |")
    out["rows"] = rows
    L += ["", "S3 requests and storage in the offloaded column: GETs scale with tokens served (measured GETs per 1M tokens above x $0.0004/1000); storage = "
          f"{shard_gb:.2f} GB of layer-0 shards x ${s3_gb_month}/GB-month, one copy for the whole fleet. Same-region S3->EC2 transfer is free; no extra CPU or network "
          "instance is needed in production (the JMeter driver is a test tool).", ""]
    # break-even
    L += ["### Break-even (what would have to change)"]
    if not q_ok:
        L.append("- Quality target not met by offloaded serving, so there is no break-even to discuss on cost.")
    elif ratio >= 1.0:
        L.append(f"- Measured offloaded capacity is {ratio * 100:.0f}% of resident: at equal GPU price the offloaded fleet is never larger than the resident one; "
                 "savings appear only at demand levels where the integer GPU count drops (see the table).")
    else:
        need_price = hourly * ratio
        L += [f"- **Same GPU price: no break-even.** Offloaded delivers {ratio * 100:.0f}% of resident tokens/s per GPU, so it needs about {1 / ratio:.2f}x the GPUs at any demand "
              f"(the integer rounding in the table can hide this at very small demand).",
              f"- **Price threshold (PROJECTED):** offloading would break even per token only if the GPU it runs on cost <= ${need_price:.3f}/h "
              f"({(1 - ratio) * 100:.0f}% below ${hourly:.3f}/h), or if offloading let it run on a cheaper GPU class. The measured VRAM reclaimed is too small to change the instance type "
              "(see the VRAM line), so the second path is not supported by this run.",
              f"- **Throughput threshold (PROJECTED):** at ${hourly:.3f}/h, offloaded capacity would have to reach {r['tps']:.1f} tok/s per GPU (resident's measured level) to tie."]
    out["break_even_price"] = hourly * ratio if ratio < 1 else None
    return L, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resident-tps", type=float, required=True)
    ap.add_argument("--cached-tps", type=float, required=True)
    ap.add_argument("--cached-gets-per-mtok", type=float, default=0.0)
    ap.add_argument("--hourly", type=float, default=2.2421 + 200 * 0.08 / 730 + 0.005)
    ap.add_argument("--demand", default="50,100,300,1000,3000")
    ap.add_argument("--headroom", type=float, default=0.30)
    a = ap.parse_args()
    scn = {"resident": {"tps": a.resident_tps, "concurrency": "-"}, "cached": {"tps": a.cached_tps, "concurrency": "-", "gets_per_mtok": a.cached_gets_per_mtok}}
    L, _ = build(scn, a.hourly, [float(x) for x in a.demand.split(",")], a.headroom)
    print("\n".join(L))


if __name__ == "__main__":
    main()
