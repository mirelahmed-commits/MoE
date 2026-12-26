#!/usr/bin/env python3
"""GO / NO-GO check, run ON THE WORKER right after `start_vllm.sh cached|s3direct` reports ready. Stdlib only.

    sudo python3 /opt/lab/plugin/ops/verify_offload.py cached        # or s3direct

It answers, with evidence, the questions that decide whether any measurement is worth taking:
  1. did the plugin load and pass its startup gates (shard parity, slot aliasing, resident copy released, kernel parity)?
  2. is the offloaded layer really executed through the cache (apply_offloaded > 0, other layers untouched)?
  3. did resident GPU memory actually drop (torch.cuda.memory_allocated freed vs the expected saving)?
  4. does a cold request really read S3, and does a repeat request really hit L1/L2 (cached) / never hit (s3direct)?
  5. NUMERICAL parity on identical inputs under controlled conditions: the plugin's startup self-test (identical activations through the resident
     and the slot Marlin kernel, tolerances in the metrics) plus two identical single requests (cold = S3 path, warm = cache path; temperature 0,
     one request at a time, nothing else running) whose per-token log-probabilities must agree over the shared token prefix.
     Generated-TEXT agreement between those two requests is recorded as INFO only and never decides GO: bf16 kernels summed in a different
     expert order can legitimately flip a late token without any numerical defect (resident-vs-resident repeats do this too).
Exit code 0 = GO, 1 = NO-GO. Nothing here fakes a counter: everything comes from /lab/metrics and the container log.
"""
import json
import subprocess
import sys
import urllib.request

BASE = "http://127.0.0.1:8080"
PROMPT = "Explain, in two sentences, why batching helps GPU inference throughput."


def call(path, body=None, headers=None, timeout=900):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


LP_MEAN_TOL = 0.15          # mean |delta logprob| over the shared token prefix (chunked-kernel rel diff 3.6e-3 gives about 0.01-0.05 per token)
LP_MAX_TOL = 0.50           # worst single token
LP_MIN_SHARED = 4           # identical prompts must agree on at least this many leading tokens, or the comparison is not meaningful


def chat():
    """-> (text, [(token, logprob), ...]) for one identical request at temperature 0 (log-probs requested)."""
    out = call("/v1/chat/completions", {"model": "qwen4-int4", "messages": [{"role": "user", "content": PROMPT}],
                                        "max_tokens": 24, "temperature": 0, "seed": 1, "logprobs": True, "top_logprobs": 0},
               headers={"X-Lab-Phase": "verify", "X-Lab-Domain": "tech_gpu", "X-Lab-Prompt-Id": "verify-1"})
    ch = out["choices"][0]
    lps = [(t.get("token"), t.get("logprob")) for t in ((ch.get("logprobs") or {}).get("content") or [])]
    return ch["message"]["content"], lps


def logprob_parity(l1, l2):
    """Compare per-token log-probs of two identical requests over their shared token prefix -> (n_shared, mean_abs, max_abs)."""
    n = 0
    for (t1, _), (t2, _) in zip(l1, l2):
        if t1 != t2:
            break
        n += 1
    if n == 0:
        return 0, None, None
    d = [abs(l1[i][1] - l2[i][1]) for i in range(n) if l1[i][1] is not None and l2[i][1] is not None]
    return n, (sum(d) / len(d) if d else None), (max(d) if d else None)


def first_layer(m):
    return m["layers"][sorted(m["layers"], key=int)[0]]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "cached"
    res, log = [], subprocess.run(["docker", "logs", "qwen4"], capture_output=True, text=True)
    text = log.stdout + log.stderr

    def check(name, ok, detail=""):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    check("plugin patched the MoE method", "[lab-expertcache] patched CompressedTensorsWNA16MoEMethod" in text)
    check("no FATAL from the plugin", "[lab-expertcache] FATAL" not in text)
    check("gate 1 shard parity", "gate 1 OK" in text)
    check("gates 2+3 aliasing / resident copy released", "gate 2 OK" in text)
    check("ACTIVE for every target layer", "[lab-expertcache] ACTIVE layer" in text)
    m = call("/lab/metrics")
    check("metrics report built == targets", m.get("built") == m.get("targets"), f"built={m.get('built')} targets={m.get('targets')}")
    for li, layer in m.get("layers", {}).items():
        rel = layer["resident_release"]
        freed, want = rel.get("cuda_freed_bytes"), rel["expected_saving_bytes"]
        check(f"layer {li}: GPU memory released", freed is not None and freed >= 0.5 * want,
              f"freed {None if freed is None else round(freed / 2**20, 1)} MiB of expected {round(want / 2**20, 1)} MiB "
              f"({rel['gpu_slots']} slots of {layer['cache']['num_experts']})")
    st = m.get("selftest", {})
    for li, s in st.items():
        check(f"layer {li}: kernel parity (resident Marlin == slot Marlin)", s.get("status") == "ok", json.dumps(s)[:300])
    print(f"      GPU now: allocated {m['gpu']['allocated'] / 2**30:.2f} GiB, reserved {m['gpu']['reserved'] / 2**30:.2f} GiB, "
          f"nvidia-smi {m.get('gpu_nvidia_smi')}")

    # ---- live request path
    call("/lab/control", {"cmd": "reset_cache"})
    call("/lab/control", {"cmd": "origin", "name": "inference"})
    a0 = call("/lab/metrics")
    text1, lp1 = chat()
    a1 = call("/lab/metrics")
    text2, lp2 = chat()
    a2 = call("/lab/metrics")
    act = lambda x: x["activity"]
    check("request 1 went through the offloaded layer", act(a1)["apply_offloaded"] > act(a0)["apply_offloaded"],
          f"apply_offloaded {act(a0)['apply_offloaded']} -> {act(a1)['apply_offloaded']}")
    cov = a1.get("coverage") or {}
    N = cov.get("expected_moe_layers") or 0
    if N:                                                   # ALL-LAYER mode: no routed layer may run resident; every layer must have executed
        check(f"ALL-LAYER: built layers == 0..{N - 1}", sorted(a1.get("built", [])) == list(range(N)), f"built={a1.get('built')}")
        check("ALL-LAYER: no MoE layer ran the resident path", act(a1)["apply_other_layers"] == 0 and not cov.get("resident_path_calls_by_layer"),
              f"apply_other_layers={act(a1)['apply_other_layers']} {cov.get('resident_path_calls_by_layer')}")
        ran = [i for i in range(N) if (cov.get("apply_by_layer") or {}).get(str(i), 0) > 0]
        check(f"ALL-LAYER: every layer executed through the cache (per-layer counters)", len(ran) == N, f"{len(ran)}/{N} layers ran; never executed: {cov.get('layers_never_executed')}")
        check(f"ALL-LAYER: kernel parity ok on every layer", all(st.get(li, {}).get("status") == "ok" for li in map(str, range(N))) if (st := m.get("selftest", {})) else False,
              f"{sum(1 for v in m.get('selftest', {}).values() if v.get('status') == 'ok')}/{N} ok")
        fr = [li for li, lay in m.get("layers", {}).items() if (lay["resident_release"].get("cuda_freed_bytes") or 0) < 0.5 * lay["resident_release"]["expected_saving_bytes"]]
        check("ALL-LAYER: resident expert tensors released on every layer", not fr and len(m.get("layers", {})) == N, f"not released: {fr}")
    else:
        check("other layers still ran their own resident experts", act(a1)["apply_other_layers"] > 0, f"apply_other_layers={act(a1)['apply_other_layers']}")

    def inf(x):
        return first_layer(x)["cache"]["by_origin"]["inference"]
    d1 = {k: inf(a1)[k] - inf(a0)[k] for k in ("s3_gets", "gpu_hits", "gpu_misses", "host_hits", "bypass_loads", "evictions_gpu")}
    d2 = {k: inf(a2)[k] - inf(a1)[k] for k in d1}
    print(f"      request 1 (cold): {d1}\n      request 2 (same prompt, immediately after): {d2}")
    if first_layer(a1)["cache"].get("host_policy") != "authoritative":
        check("request 1 read expert weights from S3", d1["s3_gets"] > 0)
    check("both requests answered", bool(text1) and bool(text2), repr(text1[:80]))
    n_sh, lp_mean, lp_max = logprob_parity(lp1, lp2)
    check(f"log-probs available for both requests ({len(lp1)} / {len(lp2)} tokens)", bool(lp1) and bool(lp2))
    check(f"numerical parity, cold (S3) vs warm (cache) path, identical input: shared prefix >= {LP_MIN_SHARED} tokens",
          n_sh >= LP_MIN_SHARED, f"{n_sh} identical leading tokens of {min(len(lp1), len(lp2))}")
    check(f"numerical parity: mean |delta logprob| <= {LP_MEAN_TOL} and max <= {LP_MAX_TOL} over the shared prefix",
          lp_mean is not None and lp_mean <= LP_MEAN_TOL and lp_max <= LP_MAX_TOL,
          f"mean {None if lp_mean is None else round(lp_mean, 5)}, max {None if lp_max is None else round(lp_max, 5)}")
    print(f"INFO  generated-text agreement between the two identical requests (NOT a gate): "
          f"{'identical' if text1 == text2 else 'DIFFERENT'}; first differing char "
          f"{None if text1 == text2 else next((i for i, (x, y) in enumerate(zip(text1, text2)) if x != y), min(len(text1), len(text2)))}")
    policy = first_layer(a2)["cache"].get("host_policy")
    if mode == "cached" and policy == "authoritative":
        d2h = lambda x: sum(l["cache"]["by_origin"]["inference"]["d2h_copies"] for l in x["layers"].values())   # noqa: E731
        s3g = lambda x: sum(l["cache"]["by_origin"]["inference"]["s3_gets"] for l in x["layers"].values())     # noqa: E731
        check("authoritative host store: no S3 GET and no weight write-back in either request", s3g(a2) - s3g(a0) == 0 and d2h(a2) - d2h(a0) == 0,
              f"s3_gets {s3g(a2) - s3g(a0)}, d2h_copies {d2h(a2) - d2h(a0)}")
        check("every layer's host store is complete", all(l["cache"].get("host_complete") for l in a2["layers"].values()),
              f"{sum(1 for l in a2['layers'].values() if l['cache'].get('host_complete'))}/{len(a2['layers'])} complete")
        check("request 2 reused GPU-resident experts (hits)", d2["gpu_hits"] > 0)
    elif mode == "cached":
        check("request 2 reused cached experts (GPU or RAM hits)", d2["gpu_hits"] + d2["host_hits"] > 0)
        check("request 2 needed fewer S3 GETs than request 1", d2["s3_gets"] < d1["s3_gets"], f"{d2['s3_gets']} < {d1['s3_gets']}")
    else:
        check("s3direct never hits a cache", d1["gpu_hits"] + d2["gpu_hits"] + d1["host_hits"] + d2["host_hits"] == 0)
        check("s3direct fetched again on request 2", d2["s3_gets"] > 0)
    print("\nGO" if all(res) else "\nNO-GO: read the FAIL lines, then `docker logs qwen4 | grep lab-expertcache`")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
