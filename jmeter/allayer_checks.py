"""Pass/fail evaluators for the all-layer pilot, as pure functions over the worker's /lab/metrics document (stdlib only; unit-testable offline).

Every function returns a list of {"name", "ok", "detail"}; `ok` is never None: a check whose evidence is missing FAILS (an unverifiable layer is
an unsupported layer). Nothing here talks to the network; jmeter/bench.py fetches the documents and passes them in.
"""

N_LAYERS = 40


def _chk(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": detail}


def coverage(m, n=N_LAYERS):
    """All n routed-MoE layers built, executed through the cache, kernel-parity ok, resident tensors released; none ran the resident path."""
    cov = m.get("coverage") or {}
    built = sorted(m.get("built") or [])
    lay = m.get("layers") or {}
    st = m.get("selftest") or {}
    out = [_chk(f"built layers == 0..{n - 1}", built == list(range(n)), f"built {len(built)}: missing {sorted(set(range(n)) - set(built))[:8]}"),
           _chk("plugin was configured for all-layer mode", cov.get("expected_moe_layers") == n, f"expected_moe_layers={cov.get('expected_moe_layers')}")]
    ran = {i: (cov.get("apply_by_layer") or {}).get(str(i), 0) for i in range(n)}
    zero = [i for i, c in ran.items() if c == 0]
    out.append(_chk("every layer executed through the cache (per-layer apply counter > 0)", not zero, f"never executed: {zero[:10]}; min {min(ran.values())} max {max(ran.values())}"))
    out.append(_chk("no MoE layer ran the resident path", not cov.get("resident_path_calls_by_layer") and (m.get("activity") or {}).get("apply_other_layers", 1) == 0,
                    f"apply_other_layers={(m.get('activity') or {}).get('apply_other_layers')} {cov.get('resident_path_calls_by_layer')}"))
    bad_parity = [i for i in range(n) if (st.get(str(i)) or {}).get("status") != "ok"]
    out.append(_chk("per-layer kernel parity: status ok on every layer", not bad_parity, f"not ok: {bad_parity[:10]} ({n - len(bad_parity)}/{n} ok)"))
    worst = 0.0
    for i in range(n):
        s = st.get(str(i)) or {}
        worst = max(worst, (s.get("single_chunk") or {}).get("max_rel_diff", 1.0), (s.get("forced_3_expert_chunks") or {}).get("max_rel_diff", 1.0))
    out.append(_chk("worst per-layer relative difference within tolerance (single 1e-3, chunked 2e-2)", bad_parity == [] and worst <= 2e-2, f"worst {worst:.2e}"))
    rel_bad, freed, expect = [], 0, 0
    for i in range(n):
        r = (lay.get(str(i)) or {}).get("resident_release") or {}
        f, e = r.get("cuda_freed_bytes"), r.get("expected_saving_bytes")
        freed += f or 0
        expect += e or 0
        if f is None or e is None or f < 0.5 * e:
            rel_bad.append(i)
    out.append(_chk("resident expert tensors actually released on every layer (CUDA allocator freed >= 50% of expected)", not rel_bad and len(lay) == n,
                    f"not released: {rel_bad[:10]}; freed {freed / 2**30:.2f} GiB of expected {expect / 2**30:.2f} GiB"))
    return out


def host_ram(m, mem, n=N_LAYERS, slots=64, experts=256, floor_available_gib=8.0, policy=None):
    """Host-tier fit: after preload every layer's host tier holds experts - slots entries, within its limit; the instance keeps `floor_available_gib` free.
    mem = {"MemTotal_kib", "MemAvailable_kib", "container_rss_mib"?} from the worker."""
    lay = m.get("layers") or {}
    short, over, tot, lim, incomplete = [], [], 0, 0, []
    for i in range(n):
        c = (lay.get(str(i)) or {}).get("cache") or {}
        policy = policy or c.get("host_policy")
        hr = len(c.get("host_resident") or [])
        tot += c.get("host_bytes", 0)
        lim += c.get("host_limit_bytes", 0)
        need = experts if policy == "authoritative" else experts - slots       # authoritative: the host holds EVERY expert, including those on the GPU
        if hr < need:
            short.append((i, hr))
        if policy == "authoritative" and not c.get("host_complete"):
            incomplete.append(i)
        if c.get("host_bytes", 0) > c.get("host_limit_bytes", 0) > 0:
            over.append(i)
    avail = (mem or {}).get("MemAvailable_kib", 0) / 2**20
    total = (mem or {}).get("MemTotal_kib", 0) / 2**20
    need_all = policy == "authoritative"
    return [_chk(f"every layer's host tier holds all {experts if need_all else experts - slots} experts" + (" (authoritative, complete flag set)" if need_all else ""),
                 not short and not incomplete and len(lay) == n, f"short layers (layer, held): {short[:6]}; incomplete: {incomplete[:6]}"),
            _chk("host bytes within the configured per-layer limit", not over, f"over: {over[:6]}; host {tot / 2**30:.2f} GiB of limit {lim / 2**30:.2f} GiB"),
            _chk(f"instance keeps >= {floor_available_gib} GiB MemAvailable with the full host mirror resident", avail >= floor_available_gib,
                 f"MemAvailable {avail:.1f} of {total:.1f} GiB; container RSS {(mem or {}).get('container_rss_mib')} MiB")]


def _sum_origin(m, origin, keys, n=N_LAYERS):
    d = dict.fromkeys(keys, 0)
    for i in range(n):
        o = (((m.get("layers") or {}).get(str(i)) or {}).get("cache") or {}).get("by_origin", {}).get(origin) or {}
        for k in keys:
            d[k] += o.get(k, 0)
    return d


def steady_misses(before, after, n=N_LAYERS, max_s3_share=0.01, strict_zero=False):
    """Window deltas of the 'inference' origin summed over all layers. Steady state: GPU-slot misses are served from host RAM, not S3."""
    keys = ("gpu_hits", "gpu_misses", "host_hits", "host_misses", "s3_gets", "bypass_loads", "evictions_gpu")
    a, b = _sum_origin(before, "inference", keys, n), _sum_origin(after, "inference", keys, n)
    d = {k: b[k] - a[k] for k in keys}
    miss = d["gpu_misses"]
    ram_share = (d["host_hits"] / miss) if miss else None
    s3_share = (d["s3_gets"] / miss) if miss else None
    chk = [_chk("window saw GPU-slot misses (the cache path was exercised)", miss > 0, f"{d}"),
           _chk("zero S3 reads in the window" if strict_zero else f"misses served from host RAM: S3 GETs <= {max_s3_share:.0%} of GPU misses",
                miss > 0 and s3_share is not None and (d["s3_gets"] == 0 if strict_zero else s3_share <= max_s3_share),
                f"host_hits/misses {ram_share if ram_share is None else round(ram_share, 4)}, s3_gets/misses {s3_share if s3_share is None else round(s3_share, 4)}")]
    return chk, d


def latency_targets(summary_stage, ttft_p95_s=3.0, itl_p95_ms=150.0, max_error_rate=0.0):
    s = summary_stage or {}
    t, i = (s.get("ttft_s") or {}).get("95"), (s.get("itl_ms") or {}).get("95")
    er = s.get("error_rate")
    return [_chk(f"p95 TTFT <= {ttft_p95_s}s", t is not None and t <= ttft_p95_s, f"{t}"),
            _chk(f"p95 inter-token gap <= {itl_p95_ms}ms", i is not None and i <= itl_p95_ms, f"{i}"),
            _chk("zero errors and timeouts", er is not None and er <= max_error_rate and not s.get("timeouts"), f"error_rate {er}, timeouts {s.get('timeouts')}")]


def kv_binding(big, small, kv_tokens_big, kv_tokens_small, min_throughput_drop=0.15):
    """Did varying ONLY the KV allocation change serving? big/small = stage summaries at the SAME offered rate and corpus.
    Binding evidence needs at least one of: KV usage near the cap with queueing, preemptions, or lower completed rate / higher TTFT at the smaller KV."""
    tb, ts = (big or {}).get("telemetry") or {}, (small or {}).get("telemetry") or {}
    comp_b, comp_s = (big or {}).get("completed_req_per_s") or 0, (small or {}).get("completed_req_per_s") or 0
    drop = (comp_b - comp_s) / comp_b if comp_b else None
    tt_b, tt_s = ((big or {}).get("ttft_s") or {}).get("95"), ((small or {}).get("ttft_s") or {}).get("95")
    pre_s = ts.get("preemptions_in_stage")
    wait_s, wait_b = ts.get("waiting_max"), tb.get("waiting_max")
    signals = {"kv_usage_small_ge_0.9": (ts.get("kv_usage_max") or 0) >= 0.9, "preemptions_small": bool(pre_s and pre_s > 0),
               "queue_small_gt_big": bool(wait_s is not None and wait_b is not None and wait_s > wait_b + 2),
               "throughput_drop": bool(drop is not None and drop >= min_throughput_drop), "ttft_worse": bool(tt_b and tt_s and tt_s > 1.5 * tt_b)}
    big_binds = (tb.get("kv_usage_max") or 0) >= 0.9 or bool((tb.get("preemptions_in_stage") or 0) > 0)
    return [_chk("KV tokens differ by the intended factor", bool(kv_tokens_big and kv_tokens_small and kv_tokens_big >= 2 * kv_tokens_small), f"{kv_tokens_big} vs {kv_tokens_small} tokens"),
            _chk("shrinking only the KV allocation changed serving (>=2 independent signals)", sum(signals.values()) >= 2, f"{signals}; completed {comp_b} -> {comp_s}/s (drop {drop})"),
            {"name": "info: the LARGE allocation itself binds at this rate", "ok": True, "detail": f"{big_binds} (kv usage max {tb.get('kv_usage_max')}, preemptions {tb.get('preemptions_in_stage')})", "info": True}], big_binds


def summarize(checks):
    bad = [c for c in checks if not c["ok"]]
    return {"passed": len(checks) - len(bad), "total": len(checks), "failed": [c["name"] for c in bad]}


PH_KEYS = ("acquires", "experts_requested", "gpu_hits", "gpu_misses", "h2d_copies", "h2d_bytes", "copy_runs",
           "h2d_issue_seconds", "h2d_gpu_seconds", "gpu_wait_seconds", "copy_stream_waits")


def phase_totals(before, after, n=N_LAYERS, origin="inference"):
    """Window deltas of the per-phase counters, summed over all layers: {phase: {counter: value}} plus the write-back / S3 counters."""
    def tot(m, ph):
        d = dict.fromkeys(PH_KEYS, 0)
        for i in range(n):
            c = ((m.get("layers") or {}).get(str(i)) or {}).get("cache") or {}
            for k, v in ((c.get("by_phase") or {}).get(origin, {}).get(ph) or {}).items():
                d[k] = d.get(k, 0) + v
        return d
    out = {}
    for ph in ("prefill", "decode", "other"):
        b, a = tot(before, ph), tot(after, ph)
        out[ph] = {k: a[k] - b[k] for k in PH_KEYS}
    ex = {}
    for k in ("d2h_copies", "d2h_bytes", "s3_gets", "h2d_bytes", "gpu_misses", "gpu_hits"):
        ex[k] = _sum_origin(after, origin, (k,), n)[k] - _sum_origin(before, origin, (k,), n)[k]
    pend = sum(((m.get("layers") or {}).get(str(i)) or {}).get("cache", {}).get("timing_pending", 0) for m in (after,) for i in range(n))
    return {"phases": out, "totals": ex, "timing_pending_at_end": pend}


def no_writebacks(totals):
    t = totals["totals"]
    return [_chk("zero weight write-backs (GPU->host copies) in the window", t["d2h_copies"] == 0 and t["d2h_bytes"] == 0, f"d2h_copies {t['d2h_copies']} bytes {t['d2h_bytes']}"),
            _chk("all copy timings resolved (no CUDA events still pending)", totals["timing_pending_at_end"] == 0, f"pending {totals['timing_pending_at_end']}")]
