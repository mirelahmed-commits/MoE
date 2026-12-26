#!/usr/bin/env python3
"""Business benchmark report from the SAVED artifacts of one unattended run (jmeter/bench.py).

    python3 analysis/bench_report.py RUN_DIR [--out DIR] [--slo-ttft 3 --slo-e2e 12 --slo-ttft-long 10 --slo-e2e-long 25]
                                             [--gpu-hourly 2.2421] [--ebs-hourly 0.0219] [--ipv4-hourly 0.005]

RUN_DIR = results-s3/<run id>  (what scripts/pull_results.sh brings back: <arm>/driver/..., <arm>/worker/...).
Everything is recomputed from per-request records, so the latency targets can be changed AFTER the run without re-running anything.

  1. matched comparison (same KV bytes, workload, generation settings): per concurrency, p95 TTFT, p95 request latency (JMeter,
     whole response), throughput, S3 traffic, failed requests; steady-state and peak VRAM per arm.
  2. capacity ladders (KV-bound pair and utilisation-sized pair): per step SLO verdict; the HIGHEST SUSTAINED load of a mode = the
     largest concurrency c such that the step at c AND every smaller step passed the targets; throughput and estimated cost per
     million output tokens at that load.
Cost per million output tokens = worker $/hour / (output tokens per second * 3600) * 1e6. Worker only (the CPU driver is the load generator,
not part of serving). Prices are inputs (third-party figures, not read from AWS).
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jmeter"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib  # noqa: E402
import fleet_econ  # noqa: E402


def jload(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def arm_dirs(run):
    out = {}
    for d in sorted(Path(run).iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        root = d / "driver" if (d / "driver").is_dir() else d
        arm = jload(root / "arm.json")
        if arm:
            out[d.name] = (root, arm, (d / "worker") if (d / "worker").is_dir() else None)
    return out


def inference_delta(phase_dir):
    a, b = jload(phase_dir / "metrics_before.json"), jload(phase_dir / "metrics_after.json")
    res = {"s3_gets": 0, "s3_bytes": 0, "bypass_loads": 0, "preload_gets": 0, "preload_bytes": 0, "gpu_hits": 0, "gpu_misses": 0,
           "host_hits": 0, "host_misses": 0}
    if not a or not b:
        return res
    for li, lb in (b.get("layers") or {}).items():
        la = (a.get("layers") or {}).get(li)
        if not la:
            continue
        ba, bb = la["cache"]["by_origin"], lb["cache"]["by_origin"]
        for k_out, origin, k in (("s3_gets", "inference", "s3_gets"), ("s3_bytes", "inference", "s3_bytes"), ("bypass_loads", "inference", "bypass_loads"),
                                 ("gpu_hits", "inference", "gpu_hits"), ("gpu_misses", "inference", "gpu_misses"),
                                 ("host_hits", "inference", "host_hits"), ("host_misses", "inference", "host_misses"),
                                 ("preload_gets", "preload", "s3_gets"), ("preload_bytes", "preload", "s3_bytes")):
            res[k_out] += bb[origin].get(k, 0) - ba[origin].get(k, 0)
    return res


def jmeter_cell(phase_dir):
    rows = []
    try:
        rows = [r for r in csv.DictReader(open(phase_dir / "jmeter" / "run.jtl")) if r["label"].startswith("chat")]
    except OSError:
        return None
    if not rows:
        return None
    lat = [int(r["elapsed"]) / 1000 for r in rows if r["success"] == "true"]
    ts = [int(r["timeStamp"]) for r in rows]
    wall = (max(ts[i] + int(rows[i]["elapsed"]) for i in range(len(rows))) - min(ts)) / 1000
    toks = sum(int(r["out_tokens"]) for r in rows if r["success"] == "true" and r["out_tokens"].lstrip("-").isdigit() and int(r["out_tokens"]) > 0)
    return {"requests": len(rows), "failed": len(rows) - len(lat), "p50_s": benchlib.pct(lat, .5), "p95_s": benchlib.pct(lat, .95),
            "out_tok_per_s": round(toks / wall, 2) if wall else None}


def stream_cell(phase_dir, meta):
    recs = benchlib.load_jsonl(phase_dir / "stream.jsonl")
    if not recs:
        return None
    wall = (meta or {}).get("t_end", 0) - (meta or {}).get("t_start", 0)
    return benchlib.step_stats(recs, wall) if wall > 0 else benchlib.step_stats(recs, max(r["t_send"] + (r.get("e2e_s") or 0) for r in recs) - min(r["t_send"] for r in recs))


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slo-ttft", type=float, default=3.0)
    ap.add_argument("--slo-e2e", type=float, default=12.0)
    ap.add_argument("--slo-ttft-long", type=float, default=10.0)
    ap.add_argument("--slo-e2e-long", type=float, default=25.0)
    ap.add_argument("--slo-max-error-rate", type=float, default=0.0)
    ap.add_argument("--gpu-hourly", type=float, default=2.2421)
    ap.add_argument("--ebs-hourly", type=float, default=200 * 0.08 / 730)
    ap.add_argument("--ipv4-hourly", type=float, default=0.005)
    ap.add_argument("--demand", default="50,100,300,1000,3000", help="fleet model: average output tok/s the service must carry (comma list)")
    ap.add_argument("--headroom", type=float, default=0.30, help="fleet model: capacity headroom above demand")
    ap.add_argument("--quality-tol", type=int, default=1, help="fleet model: offloaded may miss at most this many more of the 40 questions than resident")
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "_report"
    out.mkdir(parents=True, exist_ok=True)
    hourly = a.gpu_hourly + a.ebs_hourly + a.ipv4_hourly
    arms = arm_dirs(run)
    summ = jload(run / "_run" / "bench_summary.json") or jload(run / "driver_run" / "bench_summary.json") or {}
    L = [f"# Business benchmark report: `{run.name}`\n",
         f"run status: **{summ.get('status', 'unknown')}**  ·  elapsed {summ.get('elapsed_min', '?')} min  ·  skipped groups: {summ.get('skipped') or 'none'}  ·  fatal: {summ.get('fatal') or 'none'}",
         f"cost basis: worker ${hourly:.4f}/h (GPU {a.gpu_hourly} + EBS {a.ebs_hourly:.4f} + IPv4 {a.ipv4_hourly}); third-party prices, not read from AWS",
         "scope: ONE offloaded layer (layer 0) of 40; the other 39 layers stay resident. Conclusions do not extend to full-model offload.\n"]

    # ---------------------------------------------------------------- run settings (reproducibility)
    L += ["## Arms and settings", "| arm | mode | status | adopted | KV tokens (vLLM) | kv | kv_mib | max_seqs | gpu_util | slots | host MiB | layers | idle MiB | steady MiB | peak MiB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    vram = {}
    for name, (root, arm, worker) in arms.items():
        c, v = arm.get("config") or {}, arm.get("vram") or {}
        vram[name] = v
        L.append(f"| {name} | {arm['mode']} | {arm.get('status')} | {arm.get('adopted')} | {arm.get('kv_tokens')} | {c.get('kv')} | {c.get('kv_mib') or '-'} | "
                 f"{c.get('max_seqs')} | {c.get('gpu_util')} | {c.get('gpu_slots')} | {c.get('host_mib')} | {c.get('layers')} | "
                 f"{fmt(v.get('idle_mib'), 0)} | {fmt(v.get('steady_mib'), 0)} | {fmt(v.get('peak_mib'), 0)} |")
    L.append("\nimage / model / revision / settings of every server start are in each arm's `status_at_ready.json` (`config`) and `vllm.log` (worker evidence).\n")

    # ---------------------------------------------------------------- 1. matched comparison
    L += ["## 1. Matched comparison (same KV bytes, workload, generation settings)",
          "JMeter columns = whole-response latency of non-streaming requests; TTFT from the streaming probe. Each cell starts from a reset cache (cached mode).\n",
          "| arm | conc | n (jmeter) | failed | p95 latency s | tok/s (jmeter) | n (stream) | p95 TTFT s | p95 e2e s | tok/s (stream) | S3 GETs | S3 MB | preload GETs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    matched = {}
    for name, (root, arm, worker) in arms.items():
        mdir = root / "M_matched"
        if not mdir.is_dir():
            continue
        for pdir in sorted(mdir.glob("M_jmeter_c*"), key=lambda p: int(p.name.rsplit("c", 1)[1])):
            c = int(pdir.name.rsplit("c", 1)[1])
            jm = jmeter_cell(pdir)
            sdir = mdir / f"M_stream_c{c}"
            sc = stream_cell(sdir, jload(sdir / "phase.json"))
            tr = inference_delta(pdir)
            tr2 = inference_delta(sdir)
            gets, byt = tr["s3_gets"] + tr2["s3_gets"], (tr["s3_bytes"] + tr2["s3_bytes"]) / 2**20
            matched[(name, c)] = {"jmeter": jm, "stream": sc, "s3_gets": gets, "s3_mb": byt}
            L.append(f"| {name} | {c} | {jm['requests'] if jm else '-'} | {jm['failed'] if jm else '-'} | {fmt(jm and jm['p95_s'])} | {fmt(jm and jm['out_tok_per_s'], 1)} | "
                     f"{sc['requests'] if sc else '-'} | {fmt(sc and sc['ttft_p95_s'])} | {fmt(sc and sc['e2e_p95_s'])} | {fmt(sc and sc['out_tok_per_s'], 1)} | "
                     f"{gets} | {byt:.0f} | {tr['preload_gets'] + tr2['preload_gets']} |")
    names = [n for n in arms if n.startswith("A_")]
    res = next((n for n in names if "resident" in n), None)
    cac = next((n for n in names if "cached" in n), None)
    if res and cac and vram.get(res, {}).get("steady_mib") and vram.get(cac, {}).get("steady_mib"):
        L.append(f"\nVRAM, same KV allocation: steady-state resident {vram[res]['steady_mib']:.0f} MiB vs cached {vram[cac]['steady_mib']:.0f} MiB "
                 f"(**{vram[res]['steady_mib'] - vram[cac]['steady_mib']:.0f} MiB saved**); peak {vram[res].get('peak_mib', 0):.0f} vs {vram[cac].get('peak_mib', 0):.0f} MiB.")

    # parity (resident vs cached, same prompts)
    if res and cac:
        pr, pc = (arms[res][0] / "P_parity" / "P_parity" / "outputs.jsonl"), (arms[cac][0] / "P_parity" / "P_parity" / "outputs.jsonl")
        A, B = {r["prompt_id"]: r for r in benchlib.load_jsonl(pr) if r.get("ok")}, {r["prompt_id"]: r for r in benchlib.load_jsonl(pc) if r.get("ok")}
        ids = sorted(set(A) & set(B))
        if ids:
            ex = sum(A[i]["text"] == B[i]["text"] for i in ids)
            L.append(f"\nOutput parity vs resident (temperature 0, {len(ids)} prompts): exact text match {ex}/{len(ids)}. "
                     "Resident-vs-resident repeats matched only 3/20 in the previous run (batching nondeterminism), so judge parity against that floor, not against 20/20.")

    # ---------------------------------------------------------------- 2. capacity ladders
    L += ["\n## 2. Capacity ladders: highest sustained load within the latency targets",
          f"targets: short prompts p95 TTFT <= {a.slo_ttft}s, p95 request <= {a.slo_e2e}s; long-context prompts p95 TTFT <= {a.slo_ttft_long}s, p95 request <= {a.slo_e2e_long}s; "
          f"error rate <= {a.slo_max_error_rate}. Recomputed here from the per-request records.\n"]
    sustained = {}
    for kdir_name, title in (("K_kvbound", "KV-bound pair (long-context prompts, small KV; cached KV = resident KV + measured VRAM saving)"),
                             ("K_util", "Utilisation-sized KV pair (vLLM sizes KV; short prompts)")):
        group = [(n, r, ar) for n, (r, ar, _) in arms.items() if (r / kdir_name).is_dir()]
        if not group:
            continue
        L += [f"### {title}", "| arm | KV tokens | conc | n | failed | p95 TTFT s | p95 e2e s | out tok/s | SLO | S3 GETs | S3 MB | preload GETs |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, root, arm in group:
            lad = jload(root / kdir_name / "ladder.json") or {}
            long_ctx = bool(lad.get("ctx_tokens"))
            slo = {"ttft_p95_s": a.slo_ttft_long if long_ctx else a.slo_ttft, "e2e_p95_s": a.slo_e2e_long if long_ctx else a.slo_e2e,
                   "max_error_rate": a.slo_max_error_rate}
            ok_so_far, best = True, None
            for pdir in sorted((root / kdir_name).glob("K_c*"), key=lambda p: int(p.name.split("c")[-1])):
                c = int(pdir.name.split("c")[-1])
                st = stream_cell(pdir, jload(pdir / "phase.json"))
                if not st:
                    continue
                passed, why = benchlib.slo_check(st, slo)
                tr = inference_delta(pdir)
                ok_so_far = ok_so_far and passed
                if ok_so_far:
                    best = (c, st)
                L.append(f"| {name} | {arm.get('kv_tokens')} | {c} | {st['requests']} | {st['failed']} | {fmt(st['ttft_p95_s'])} | {fmt(st['e2e_p95_s'])} | "
                         f"{fmt(st['out_tok_per_s'], 1)} | {'PASS' if passed else 'FAIL'} | {tr['s3_gets']} | {tr['s3_bytes'] / 2**20:.0f} | {tr['preload_gets']} |")
            sustained[(kdir_name, name)] = best
        L.append("")
        L += ["| arm | highest sustained concurrency | out tok/s there | $ per 1M output tokens | worker $/h |", "|---|---|---|---|---|"]
        for name, root, arm in group:
            best = sustained.get((kdir_name, name))
            if best:
                c, st = best
                usd = hourly / (st["out_tok_per_s"] * 3600) * 1e6 if st["out_tok_per_s"] else None
                L.append(f"| {name} | {c} | {fmt(st['out_tok_per_s'], 1)} | {fmt(usd)} | {hourly:.3f} |")
            else:
                L.append(f"| {name} | none (even the lowest step failed the targets) | - | - | {hourly:.3f} |")
        L.append("")
    # ---------------------------------------------------------------- 3. sustained run
    S3_GET = 0.0004 / 1000
    for name, (root, arm, worker) in arms.items():
        sd = root / "S_sustained"
        if not sd.is_dir():
            continue
        L += [f"\n## 3. Sustained run: {name}", f"concurrency {((arm.get('sustained_choice') or {}).get('concurrency'))}; choice: {(arm.get('sustained_choice') or {}).get('reason')}; "
              f"epochs planned {(arm.get('sustained_choice') or {}).get('epochs_planned')}, epochs that fit {(arm.get('sustained_choice') or {}).get('epochs_that_fit')}.",
              "| epoch | n | failed | p50 s | p95 s | p99 s | out tok/s | req/s | S3 GETs | S3 MB | preload GETs | GPU hit | RAM hit |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        tot_tok, tot_wall, tot_gets, tot_pre, fails, n_all = 0, 0.0, 0, 0, 0, 0
        for pdir in sorted(sd.glob("S_epoch*")):
            jm = jmeter_cell(pdir)
            if not jm:
                continue
            tr = inference_delta(pdir)
            ph = jload(pdir / "phase.json") or {}
            wall = ph.get("t_end", 0) - ph.get("t_start", 0)
            gh = tr["gpu_hits"] / max(1, tr["gpu_hits"] + tr["gpu_misses"])
            rh = tr["host_hits"] / max(1, tr["host_hits"] + tr["host_misses"])
            rps = (jm["requests"] - jm["failed"]) / wall if wall else None
            L.append(f"| {pdir.name} | {jm['requests']} | {jm['failed']} | {fmt(jm['p50_s'])} | {fmt(jm['p95_s'])} | - | {fmt(jm['out_tok_per_s'], 1)} | {fmt(rps, 2)} | "
                     f"{tr['s3_gets']} | {tr['s3_bytes'] / 2**20:.0f} | {tr['preload_gets']} | {gh:.3f} | {rh:.3f} |")
            tot_tok += (jm["out_tok_per_s"] or 0) * wall; tot_wall += wall; tot_gets += tr["s3_gets"]; tot_pre += tr["preload_gets"]
            fails += jm["failed"]; n_all += jm["requests"]
        if tot_wall:
            tps = tot_tok / tot_wall
            gpu_usd = hourly * tot_wall / 3600
            s3_usd = (tot_gets + tot_pre) * S3_GET
            L.append(f"\nsustained total: {tot_wall / 60:.0f} min, {n_all} requests, {fails} failed, {tps:.1f} output tok/s average; worker ${gpu_usd:.3f} + S3 requests ${s3_usd:.4f} "
                     f"-> **${(gpu_usd + s3_usd) / max(1.0, tot_tok) * 1e6:.2f} per 1M output tokens** (sustained average; GPU time + S3 GETs incl. preload; in-region transfer free).")

    # ---------------------------------------------------------------- 4. INT4 quality (offloaded vs resident, same checkpoint)
    qs = {n: jload(r / "Q_quality" / "Q_quality" / "quality.json") for n, (r, _, _) in arms.items()}
    qs = {n: q for n, q in qs.items() if q}
    if qs:
        L += ["\n## 4. INT4 quality check (40 fixed questions with expected answers, temperature 0, exact-match)", "| arm | correct | accuracy | parsed answers | truncated at max_tokens | failed requests |", "|---|---|---|---|---|---|"]
        for n, q in qs.items():
            L.append(f"| {n} | {q['correct']}/{q['n']} | {q['accuracy']:.3f} | {q['parsed']} | {q['truncated']} | {q['request_failures']} |")
        ks = [n for n in qs]
        if len(ks) == 2:
            a_, b_ = ({r['id']: r for r in qs[k]['rows']} for k in ks)
            agree = sum(a_[i]["correct"] == b_[i]["correct"] for i in a_)
            L.append(f"\nper-question agreement on right/wrong between the two arms: {agree}/{len(a_)}. With n=40 one question is 2.5 points, so differences of 1-3 questions are within noise. "
                     "Resident INT4 vs higher-precision quality/speed: **unmeasured** (no higher-precision baseline was run).")

    # ---------------------------------------------------------------- 5. startup (separate from serving)
    L += ["\n## 5. Startup (reported separately from serving metrics)", "| arm | seconds from arm start to ready | adopted boot server | vLLM load lines (worker vllm.log) |", "|---|---|---|---|"]
    for name, (root, arm, worker) in arms.items():
        lines = []
        try:
            import re
            txt = open(worker / "vllm.log", errors="ignore").read() if worker else ""
            lines = re.findall(r"(Model loading took [\d.]+ GiB memory and [\d.]+ seconds|init engine \(profile, create kv cache, warmup model\) took [\d.]+ s|Time spent downloading weights[^:]*: [\d.]+ seconds)", txt)
        except OSError:
            pass
        L.append(f"| {name} | {arm.get('ready_after_s')} | {arm.get('adopted')} | {'; '.join(lines[-3:]) or '-'} |")

    # ---------------------------------------------------------------- 6. fleet economics
    L += ["\n## 6. Fleet economics: resident vs offloaded serving",
          "**MEASURED** = read from this run's artifacts. **PROJECTED** = arithmetic on the stated assumptions. Capacity per GPU is the output tok/s measured at the highest TESTED "
          "concurrency that met the latency, error and quality targets, so it is a lower bound on what a GPU can carry; the ladder stopped where it stopped.\n"]
    vr = vram.get("A_resident_matched", {}).get("steady_mib")
    vc = vram.get("A_cached_matched", {}).get("steady_mib")
    if vr and vc:
        L.append(f"**MEASURED VRAM reclaimed per GPU (steady-state, same KV allocation): {vr - vc:.0f} MiB** ({(vr - vc) / 46068 * 100:.2f}% of the 46,068 MiB card; one offloaded layer of 40). "
                 "That is far too little to move to a smaller GPU class, so this report does not model one.")
    else:
        L.append("MEASURED VRAM reclaimed: unavailable (matched pair incomplete).")
    quality = None
    qa, qb = qs.get("A_resident_matched"), qs.get("A_cached_matched")
    if qa and qb:
        quality = {"resident": qa["correct"], "cached": qb["correct"], "n": qa["n"]}

    def point_matched(arm_name):
        best = None
        for (nm, c), v in sorted(matched.items(), key=lambda kv: kv[0][1]):
            if nm != arm_name or not v.get("stream"):
                continue
            st_ = v["stream"]
            ok_, _ = benchlib.slo_check(st_, {"ttft_p95_s": a.slo_ttft, "e2e_p95_s": a.slo_e2e, "max_error_rate": a.slo_max_error_rate})
            if not ok_ or (v.get("jmeter") or {}).get("failed"):
                break                                            # highest SUSTAINED = every smaller step passed too
            sdir = arms[nm][0] / "M_matched" / f"M_stream_c{c}"
            tr_ = inference_delta(sdir)
            mt = max(1.0, st_["output_tokens"]) / 1e6
            best = {"concurrency": c, "tps": st_["out_tok_per_s"], "ttft_p95_s": round(st_["ttft_p95_s"], 2), "e2e_p95_s": round(st_["e2e_p95_s"], 2),
                    "gets_per_mtok": tr_["s3_gets"] / mt, "bytes_per_mtok": tr_["s3_bytes"] / mt, "preload_gets": tr_["preload_gets"]}
        return best

    def point_kvbound(arm_name):
        b_ = sustained.get(("K_kvbound", arm_name))
        if not b_:
            return None
        c, st_ = b_
        tr_ = inference_delta(arms[arm_name][0] / "K_kvbound" / f"K_c{c:03d}")
        mt = max(1.0, st_["output_tokens"]) / 1e6
        return {"concurrency": c, "tps": st_["out_tok_per_s"], "ttft_p95_s": round(st_["ttft_p95_s"], 2), "e2e_p95_s": round(st_["e2e_p95_s"], 2),
                "gets_per_mtok": tr_["s3_gets"] / mt, "bytes_per_mtok": tr_["s3_bytes"] / mt, "preload_gets": tr_["preload_gets"]}

    demand = [float(x) for x in a.demand.split(",")]
    fleet_json = {}
    for title, fn, nr, nc in (("Scenario 1: short chat prompts (matched comparison, same KV)", point_matched, "A_resident_matched", "A_cached_matched"),
                              ("Scenario 2: long-context prompts, KV-bound (cached KV = resident KV + measured saving)", point_kvbound, "C_resident_kvbound", "C_cached_kvbound")):
        if nr not in arms and nc not in arms:
            continue
        L += [f"\n### {title}"]
        scn = {"resident": fn(nr) if nr in arms else None, "cached": fn(nc) if nc in arms else None}
        if not scn["resident"] or not scn["cached"]:
            missing = [m for m, v in scn.items() if not v]
            L.append(f"_no operating point that met the targets for: {', '.join(missing)}. No fleet comparison is claimed for this scenario; the ladders above show where each mode failed._")
            fleet_json[title] = {"computed": False, "missing": missing}
            continue
        lines, summ = fleet_econ.build(scn, hourly, demand, a.headroom, quality if "Scenario 1" in title else quality, a.quality_tol)
        L += lines
        fleet_json[title] = {k: v for k, v in summ.items() if k != "rows"}
        fleet_json[title]["rows"] = [list(r_) for r_ in summ.get("rows", [])]
    sc_ = next((arm for n_, (r_, arm, w_) in arms.items() if n_ == "A_cached_matched"), None)
    sus = [s_ for s_ in [jload(arms["A_cached_matched"][0] / "S_sustained" / "ladder.json")] if s_] if "A_cached_matched" in arms else []
    if "A_cached_matched" in arms and (arms["A_cached_matched"][0] / "S_sustained").is_dir():
        ch = (sc_ or {}).get("sustained_choice") or {}
        L.append(f"\n**MEASURED sustained cached run:** concurrency {ch.get('concurrency')} ({ch.get('reason')}); see section 3 for per-epoch numbers. "
                 "If no matched step met the targets this run is a DIAGNOSTIC at the lowest concurrency, not an operating point.")
    L += ["\n**Assumptions to challenge** (all inputs): headroom %.0f%%; %d h/month; worker $%.3f/h = GPU %.4f + 200 GB EBS %.4f + IPv4 %.3f (third-party prices, not read from AWS); demand figures are illustrative "
          "averages, not forecasts; one replica = one GPU; no autoscaling lag, no multi-AZ redundancy, no reserved/savings-plan discounts; S3 GET $0.0004/1000, storage $0.023/GB-month. "
          "Scale-up beyond the tested concurrency is NOT projected: capacity is the measured value.\n" % (a.headroom * 100, fleet_econ.HOURS, hourly, a.gpu_hourly, a.ebs_hourly, a.ipv4_hourly)]
    json.dump(fleet_json, open(out / "fleet_economics.json", "w"), indent=1, default=str)

    L += ["## Read this before quoting numbers",
          "- Same GPU, one server at a time, run sequentially: slow drift (thermals, noisy neighbours) is not controlled. Repeat the pair before relying on a small gap.",
          "- Each ladder step has few requests; p95 over ~30-100 requests is loose. Differences within the resident-vs-resident run-to-run spread are noise.",
          "- 'Highest sustained' is limited by the ladder's concurrency grid, not by a continuous search.",
          "- Preload traffic is 0 in these arms (demand-driven only); the column is there so any run that preloads reports it.",
          "- VRAM numbers are nvidia-smi at 1 Hz from the driver; steady = median during stage windows, peak = maximum in them."]
    (out / "BENCH_REPORT.md").write_text("\n".join(L) + "\n")
    json.dump({"hourly_usd": hourly, "matched": {f"{k[0]}|c{k[1]}": v for k, v in matched.items()},
               "sustained": {f"{k[0]}|{k[1]}": (v and {"concurrency": v[0], **v[1]}) for k, v in sustained.items()}, "vram": vram},
              open(out / "bench_tables.json", "w"), indent=1, default=str)
    print(f"wrote {out}/BENCH_REPORT.md and bench_tables.json")


if __name__ == "__main__":
    main()
