"""Shared helpers for the capacity benchmark (stdlib only; used by run_experiments.py on the driver and analysis/bench_report.py).

  pct / step_stats / slo_check   one load step -> p50/p95 TTFT and request latency, output tokens/s, error rate, SLO verdict
  long_rows                      deterministic, distinct long-context prompts (to make KV capacity matter)
"""
import json
import random


def pct(vals, p):
    vals = sorted(vals)
    return None if not vals else vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))]


def step_stats(recs, wall_s):
    """recs = rows of a stream.jsonl (stream_probe.one_request records). Failed requests count against the step."""
    ok = [r for r in recs if r.get("ok") and r.get("status") == 200]
    ttft = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    e2e = [r["e2e_s"] for r in ok if r.get("e2e_s") is not None]
    toks = sum(r.get("completion_tokens") or 0 for r in ok)
    n = len(recs)
    return {"requests": n, "ok": len(ok), "failed": n - len(ok), "error_rate": round((n - len(ok)) / n, 4) if n else None,
            "ttft_p50_s": pct(ttft, .5), "ttft_p95_s": pct(ttft, .95), "e2e_p50_s": pct(e2e, .5), "e2e_p95_s": pct(e2e, .95),
            "output_tokens": toks, "wall_s": round(wall_s, 3), "out_tok_per_s": round(toks / wall_s, 3) if wall_s else None,
            "req_per_s": round(len(ok) / wall_s, 4) if wall_s else None}


def slo_check(stats, slo):
    """slo = {"ttft_p95_s": x, "e2e_p95_s": y, "max_error_rate": z}. A step with no successful request never passes."""
    if not stats["ok"] or stats["ttft_p95_s"] is None or stats["e2e_p95_s"] is None:
        return False, ["no successful requests"]
    why = []
    if stats["ttft_p95_s"] > slo["ttft_p95_s"]:
        why.append(f"ttft_p95 {stats['ttft_p95_s']:.2f}s > {slo['ttft_p95_s']}s")
    if stats["e2e_p95_s"] > slo["e2e_p95_s"]:
        why.append(f"e2e_p95 {stats['e2e_p95_s']:.2f}s > {slo['e2e_p95_s']}s")
    if stats["error_rate"] > slo.get("max_error_rate", 0.0):
        why.append(f"error_rate {stats['error_rate']} > {slo.get('max_error_rate', 0.0)}")
    return not why, why


def long_rows(eval_prompts, n, target_tokens, seed, start=0):
    """n distinct long prompts of ~target_tokens (4 chars/token): each is a seeded random sample of distinct held-out eval prompts
    from ALL domains, joined into one 'notes' block with a final question. Deterministic for (seed, start): the same call gives the
    same rows in every mode, so resident and cached see byte-identical requests. Calibration prompts are never used."""
    pool = [r for r in eval_prompts if r["split"] == "eval"]
    head = "Read the notes below, then answer the final question in two sentences.\n\n"
    rows = []
    for i in range(start, start + n):
        rng = random.Random(f"{seed}-long-{i}")
        order = rng.sample(range(len(pool)), len(pool))
        parts, chars = [], len(head)
        for j in order:
            t = pool[j]["text"]
            parts.append(t)
            chars += len(t) + 2
            if chars >= target_tokens * 4:
                break
        text = head + "\n\n".join(parts[:-1]) + "\n\nFinal question: " + parts[-1]
        rows.append({"id": f"mixedlong-{target_tokens}-{i:05d}", "domain": "mixed_long", "split": "eval", "length": "long", "text": text,
                     "source_ids": [pool[j]["id"] for j in order[:len(parts)]]})
    return rows


def load_jsonl(path):
    out = []
    try:
        for line in open(path):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    except OSError:
        pass
    return out


# ----------------------------------------------------------------------------- quality check (expected answers, exact-match graded)
def quality_items():
    """40 fixed questions with unambiguous short answers: 16 arithmetic, 12 facts, 8 comparisons/logic, 4 computing basics.
    Identical in every run (no randomness), so offloaded and resident INT4 see the same prompts."""
    items = []
    for a, b in [(347, 589), (1203, 4498), (918, 267), (7001, 2999)]:
        items.append((f"What is {a} + {b}?", str(a + b)))
    for a, b in [(1000, 387), (5120, 2048), (9001, 4567), (730, 291)]:
        items.append((f"What is {a} - {b}?", str(a - b)))
    for a, b in [(23, 47), (64, 125), (88, 19), (305, 12)]:
        items.append((f"What is {a} * {b}?", str(a * b)))
    for a, b in [(144, 12), (1001, 7), (2560, 64), (915, 15)]:
        items.append((f"What is {a} / {b}?", str(a // b)))
    for q, ans in [("What is the capital of France?", "paris"), ("What is the capital of Japan?", "tokyo"), ("What is the capital of Canada?", "ottawa"),
                   ("What is the capital of Australia?", "canberra"), ("What is the chemical symbol for gold?", "au"),
                   ("What is the chemical symbol for sodium?", "na"), ("What is the largest planet in our solar system?", "jupiter"),
                   ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide"), ("How many continents are there on Earth?", "7"),
                   ("What is the boiling point of water at sea level in degrees Celsius?", "100"), ("Who wrote the play Romeo and Juliet?", "shakespeare"),
                   ("What is the square root of 144?", "12")]:
        items.append((q, ans))
    for q, ans in [("Which is larger, 9.11 or 9.9?", "9.9"), ("Which is larger, 0.5 or 0.45?", "0.5"), ("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.", "yes"),
                   ("A train travels 60 km in 1.5 hours at constant speed. What is its speed in km/h?", "40"),
                   ("How many minutes are in 3 hours?", "180"), ("What is 15% of 200?", "30"),
                   ("What comes next in the sequence 2, 4, 8, 16?", "32"), ("Is 91 a prime number? Answer yes or no.", "no")]:
        items.append((q, ans))
    for q, ans in [("How many bits are in one byte?", "8"), ("What does GPU stand for? Give the three-word expansion.", "graphics processing unit"),
                   ("In a mixture-of-experts layer that routes each token to its top 2 of 8 experts, how many experts process each token?", "2"),
                   ("What is 2 to the power of 10?", "1024")]:
        items.append((q, ans))
    tail = "\n\nThink briefly, then finish with one last line in exactly this form: ANSWER: <your final answer only>"
    return [{"id": f"quality-{i:03d}", "domain": "quality", "split": "eval", "length": "short", "text": q + tail, "expected": a}
            for i, (q, a) in enumerate(items)]


def _norm(x):
    x = x.strip().lower().strip(" .!\"'`*")
    x = x.replace(",", "")
    return x


def grade(text, expected):
    """-> (parsed answer or None, correct bool). Takes the LAST 'ANSWER:' line; numbers compare numerically, text by exact (normalised) match."""
    ans = None
    for line in (text or "").splitlines():
        low = line.lower()
        if "answer:" in low:
            ans = line[low.rindex("answer:") + 7:]
    if ans is None:
        return None, False
    a, e = _norm(ans), _norm(expected)
    try:
        return a, abs(float(a) - float(e)) < 1e-9
    except ValueError:
        return a, a == e
