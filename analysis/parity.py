#!/usr/bin/env python3
"""Output parity of an offload mode against resident inference (same prompts, temperature 0, same seed).

    python3 analysis/parity.py REF/P_parity/outputs.jsonl OTHER/P_parity/outputs.jsonl [--json out.json]

REF is the resident-eager run (the like-for-like reference); OTHER is s3direct or cached. Per prompt: exact text match,
the position of the first differing character, token counts, and the mean |logprob difference| over the generated
tokens both runs share before they diverge. bf16 Marlin kernels with a different expert order inside the reduction can
legitimately differ in the last bits, so a late divergence with tiny logprob differences is numerical noise, while an
early divergence or large logprob gaps point at a real bug (wrong weights in a slot).
"""
import argparse
import json


def load(p):
    return {r["prompt_id"]: r for r in (json.loads(l) for l in open(p)) if r.get("ok")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--json")
    a = ap.parse_args()
    R, O = load(a.ref), load(a.other)
    ids = sorted(set(R) & set(O))
    rows, exact = [], 0
    for i in ids:
        r, o = R[i], O[i]
        same = r["text"] == o["text"]
        exact += same
        first = next((k for k, (x, y) in enumerate(zip(r["text"], o["text"])) if x != y), None)
        if first is None and len(r["text"]) != len(o["text"]):
            first = min(len(r["text"]), len(o["text"]))
        lp = None
        if r.get("logprobs") and o.get("logprobs"):
            n = min(len(r["logprobs"]), len(o["logprobs"]))
            if not same:                                           # only compare tokens before the divergence
                n = min(n, max(first or 0, 0) // 4)                # ~4 chars per token: conservative
            if n:
                lp = sum(abs(x - y) for x, y in zip(r["logprobs"][:n], o["logprobs"][:n])) / n
        rows.append({"prompt_id": i, "exact_match": same, "first_diff_char": first, "ref_tokens": r.get("completion_tokens"),
                     "other_tokens": o.get("completion_tokens"), "mean_abs_logprob_diff": None if lp is None else round(lp, 5)})
    summary = {"compared": len(ids), "exact_match": exact, "exact_match_rate": round(exact / len(ids), 4) if ids else None,
               "missing_in_other": sorted(set(R) - set(O)), "rows": rows}
    for r in rows:
        print(f"{'==' if r['exact_match'] else '!='} {r['prompt_id']:<22} first_diff={r['first_diff_char']} logprobΔ={r['mean_abs_logprob_diff']}")
    print(f"\nexact text match {exact}/{len(ids)}")
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
