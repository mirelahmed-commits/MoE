#!/usr/bin/env python3
"""Report for the slot-budget pilot (bench.py --plan allayer-slots). Everything is recomputed from the saved per-request records and the saved
counter snapshots; nothing is taken from a summary that divides by the schedule length.

    python3 analysis/slots_report.py RESULTS_DIR            # e.g. results-s3/bench-2026...   (writes RESULTS_DIR/_report/SLOTS_REPORT.md)

Definitions
  offered      scheduled arrivals / schedule seconds
  completed    requests that finished OK, divided by the wall time from the first send to the last completion (drain included)
  delivered    completion tokens that finished INSIDE each rung's window / rung seconds  (what the server actually produced in that window)
  per-token    counters of the stage window (before/after snapshots) divided by the client-counted completion tokens of the same window
  cost         worker $/h / (tokens/s * 3600) * 1e6   (third-party price 2.269 $/h; GPU time only, S3 is zero in steady state)
"""
import json
import sys
from pathlib import Path

WORKER_USD_H = 2.269
TTFT_S, ITL_MS = 3.0, 150.0


def jl(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def rows(p):
    out = []
    try:
        for l in open(p):
            if l.strip():
                out.append(json.loads(l))
    except OSError:
        pass
    return out


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def adir(root, arm):
    for c in (root / arm / "driver", root / arm):
        if (c / "arm.json").exists():
            return c
    return None


def f(x, nd=2):
    return "-" if x is None else (f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}")


def stage_stats(reqs, lo, hi):
    """Requests that completed OK inside [lo, hi] of the stage clock; tokens delivered in that window."""
    done = [r for r in reqs if r.get("ok") and lo <= r["t_send"] + r["e2e_s"] <= hi]
    toks = sum(r.get("completion_tokens") or r["chunks"] for r in done)
    return len(done), toks


def main(root):
    root = Path(root)
    out = [f"# Slot-budget pilot report: `{root.name}`\n", "Measured, from saved artifacts. Third-party price $2.269/h worker (not billed).\n"]
    arms = {}
    for a in ("SR_res", "SC_224", "SC_192"):
        d = adir(root, a)
        if d:
            arms[a] = {"dir": d, "arm": jl(d / "arm.json")}
    if not arms:
        print("no slot-pilot arms found under", root)
        return 1
    res = arms.get("SR_res")
    # ------------------------------------------------------------------ memory
    out.append("## 1. Memory: reclaimed VRAM, usable KV, host RAM\n")
    out.append("| arm | slots/layer | KV alloc MiB | usable KV tokens | idle VRAM MiB | peak VRAM MiB | container RSS GiB | MemAvailable GiB | host store populated |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for a, v in arms.items():
        ar, cfg, hm = v["arm"], v["arm"].get("config") or {}, v["arm"].get("host_mem") or {}
        pop = ar.get("populate") or {}
        out.append(f"| {a} | {cfg.get('gpu_slots') if ar.get('mode') == 'cached' else 'resident'} | {cfg.get('kv_mib')} | {f(ar.get('kv_tokens'))} | {f((ar.get('vram') or {}).get('idle_mib'))} | "
                   f"{f((ar.get('vram') or {}).get('peak_any_mib'))} | {f((hm.get('container_rss_mib') or 0) / 1024)} | {f((hm.get('MemAvailable_kib') or 0) / 2**20)} | "
                   f"{f(pop.get('bytes', 0) / 2**30) + ' GiB, ' + f(pop.get('s3_gets')) + ' S3 GETs' if pop else '-'} |")
    if res:
        ri, rk = (res["arm"].get("vram") or {}).get("idle_mib"), int((res["arm"].get("config") or {}).get("kv_mib") or (res["arm"].get("restart") or {}).get("kv_mib") or 0)
        out.append("")
        for a, v in arms.items():
            if a == "SR_res":
                continue
            ar = v["arm"]
            ci, ck = (ar.get("vram") or {}).get("idle_mib"), int((ar.get("config") or {}).get("kv_mib") or 0)
            if ri and ci:
                nk_r, nk_c = ri - rk, ci - ck                       # non-KV footprint = idle VRAM minus the KV allocation
                exp = 40 * (256 - int((ar.get("config") or {}).get("gpu_slots") or 256)) * 1.6875
                out.append(f"- **{a}**: non-KV GPU memory {nk_c:,.0f} MiB vs resident {nk_r:,.0f} MiB -> **reclaimed {nk_r - nk_c:,.0f} MiB** (expected from slots alone: {exp:,.0f} MiB). "
                           f"It was spent on +{ck - rk:,} MiB of KV ({f(ar.get('kv_tokens'))} vs {f(res['arm'].get('kv_tokens'))} tokens, **{(ar.get('kv_tokens') or 0) - (res['arm'].get('kv_tokens') or 0):+,}**). "
                           f"Total VRAM vs the resident reference: **{ci - ri:+,.0f} MiB** at idle ({'over' if ci - ri > 256 else 'within'} the 256 MiB same-VRAM tolerance).")
    # ------------------------------------------------------------------ low rate
    out.append("\n## 2. Low-rate latency check (targets: p95 TTFT ≤ 3 s, p95 inter-token ≤ 150 ms, zero errors)\n")
    out.append("| arm | offered req/s | scheduled | ok | failed | completed req/s (wall) | out tok/s (wall) | p95 TTFT s | p95 ITL ms | p95 e2e s | meets |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    low = {}
    for a, v in arms.items():
        d = v["dir"] / "A_low"
        reqs, ss = rows(d / "requests.jsonl"), jl(d / "stage_summary.json")
        st = (ss.get("stages") or {}).get("0") or {}
        if not reqs:
            out.append(f"| {a} | (not run) |||||||||")
            continue
        okr = [r for r in reqs if r.get("ok")]
        wall = max(r["t_send"] + r["e2e_s"] for r in reqs) - min(r["t_send"] for r in reqs)
        toks = sum(r.get("completion_tokens") or r["chunks"] for r in okr)
        t95, i95 = (st.get("ttft_s") or {}).get("95"), (st.get("itl_ms") or {}).get("95")
        meets = bool(st) and t95 is not None and t95 <= TTFT_S and i95 is not None and i95 <= ITL_MS and not st.get("failed")
        low[a] = {"meets": meets, "toks": toks, "wall": wall, "reqs": reqs}
        out.append(f"| {a} | {f(st.get('offered_req_per_s'), 3)} | {st.get('scheduled')} | {st.get('ok')} | {st.get('failed')} | {f(len(okr) / wall, 3)} | {f(toks / wall, 1)} | "
                   f"{f(t95)} | {f(i95, 0)} | {f((st.get('e2e_s') or {}).get('95'), 1)} | **{'YES' if meets else 'NO'}** |")
    # ------------------------------------------------------------------ phases
    out.append("\n## 3. Copies, misses and waits by phase (counters of the same window; per-token = client-counted completion tokens)\n")
    for a, v in arms.items():
        pt = jl(v["dir"] / "phase_totals_A_low.json")
        if not pt:
            continue
        L = low.get(a)
        out.append(f"### {a}\n")
        out.append("| phase | acquires | requested | GPU hits | GPU misses | hit rate | copies | MiB moved | copy launches | issue s (host) | copy s (GPU) | compute-stream wait s | slot-reuse waits |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ph in ("prefill", "decode", "other"):
            p = pt["phases"][ph]
            if not p["acquires"]:
                continue
            req = p["experts_requested"]
            out.append(f"| {ph} | {f(p['acquires'])} | {f(req)} | {f(p['gpu_hits'])} | {f(p['gpu_misses'])} | {f(p['gpu_hits'] / req if req else None, 3)} | {f(p['h2d_copies'])} | "
                       f"{f(p['h2d_bytes'] / 2**20, 0)} | {f(p['copy_runs'])} | {f(p['h2d_issue_seconds'], 1)} | {f(p['h2d_gpu_seconds'], 1)} | {f(p['gpu_wait_seconds'], 1)} | {f(p['copy_stream_waits'])} |")
        t = pt["totals"]
        out.append(f"\nWindow totals: GPU→host write-back copies **{t['d2h_copies']}** ({t['d2h_bytes']} B); S3 GETs **{t['s3_gets']}**; CUDA events still pending at snapshot: {pt['timing_pending_at_end']}.")
        if L and L["toks"]:
            miss = sum(pt["phases"][p]["gpu_misses"] for p in ("prefill", "decode", "other"))
            out.append(f"Per generated token ({L['toks']} tokens): **{miss / L['toks']:.0f} misses**, **{t['h2d_bytes'] / L['toks'] / 2**20:.0f} MiB** host→GPU. "
                       f"(Earlier 64-slot victim-cache run: 130 misses, 219 MiB host→GPU + 219 MiB write-back per token.)")
        out.append("")
    # ------------------------------------------------------------------ ladder
    out.append("## 4. KV-bound ladder: does the freed memory serve more traffic?\n")
    out.append("Same corpus and arrival schedule in every arm. `delivered` counts tokens finished inside each rung's window; the last rung includes drain-free production only.\n")
    ladder = {}
    for a, v in arms.items():
        d = v["dir"] / "B_kv"
        reqs, ss = rows(d / "requests.jsonl"), jl(d / "stage_summary.json")
        if not reqs:
            out.append(f"- **{a}**: ladder NOT run" + (" (it missed the low-rate targets, as designed)" if a != "SR_res" else "") + ".")
            continue
        clk = jl(d / "run_clock.json")
        rs = clk.get("stage_s", 90)
        tab = []
        for i, s_ in sorted((ss.get("stages") or {}).items(), key=lambda x: int(x[0])):
            i = int(i)
            n_ok, toks = stage_stats(reqs, i * rs, (i + 1) * rs)
            t = s_.get("telemetry") or {}
            t95, i95 = (s_["ttft_s"] or {}).get("95"), (s_["itl_ms"] or {}).get("95")
            meets = t95 is not None and t95 <= TTFT_S and i95 is not None and i95 <= ITL_MS and not s_.get("failed")
            tab.append({"rung": i, "off": s_["offered_req_per_s"], "done_in_window": n_ok / rs, "tok_s": toks / rs, "ok": s_["ok"], "sched": s_["scheduled"], "failed": s_["failed"],
                        "ttft": t95, "itl": i95, "kv": t.get("kv_usage_max"), "wait": t.get("waiting_max"), "meets": meets})
        ladder[a] = tab
    if ladder:
        out.append("| arm | rung | offered req/s | finished in window req/s | delivered out tok/s | ok / scheduled | p95 TTFT s | p95 ITL ms | KV use max | queue max | meets | $ / 1M output tokens |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for a, tab in ladder.items():
            for r in tab:
                cost = WORKER_USD_H / 3600 / r["tok_s"] * 1e6 if r["tok_s"] else None
                out.append(f"| {a} | {r['rung']} | {f(r['off'], 3)} | {f(r['done_in_window'], 3)} | {f(r['tok_s'], 1)} | {r['ok']}/{r['sched']} | {f(r['ttft'])} | {f(r['itl'], 0)} | "
                           f"{f(r['kv'])} | {f(r['wait'], 0)} | {'yes' if r['meets'] else 'no'} | {f(cost)} |")
        out.append("")
        base = ladder.get("SR_res")
        for a, tab in ladder.items():
            if a == "SR_res" or not base:
                continue
            sust = max((r["off"] for r in tab if r["meets"]), default=None)
            sust0 = max((r["off"] for r in base if r["meets"]), default=None)
            top, top0 = tab[-1], base[-1]
            out.append(f"- **{a} vs resident**: highest rung meeting BOTH targets: {f(sust, 3)} vs {f(sust0, 3)} req/s; delivered tokens at the heaviest rung: {f(top['tok_s'], 1)} vs {f(top0['tok_s'], 1)} tok/s "
                       f"(**{(top['tok_s'] / top0['tok_s'] - 1) * 100:+.0f}%**) at the same $/h, so cost per token is {top0['tok_s'] / top['tok_s']:.2f}× resident's." if top0["tok_s"] and top["tok_s"] else f"- {a}: no comparable rung.")
    out.append("\n## 5. Not measured / caveats\n")
    out.append("- The pilot's rungs are short (90 s) and few; sustained serving, drift and quality were not run.\n- Cost is GPU time only at a third-party price; one worker and one run per arm.\n"
               "- GPU time of copies is read from CUDA events; sync-free, but event timing includes any stream-queue delay.\n- Preemption counters from vLLM are not used (they looked unreliable in the earlier pilot).")
    p = root / "_report"
    p.mkdir(exist_ok=True)
    (p / "SLOTS_REPORT.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
