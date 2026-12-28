#!/usr/bin/env python3
"""Long-context workload + identical arrival schedules for the all-layer comparison (stdlib only; optional `tokenizers` for exact token counts).

    python3 jmeter/allayer_workload.py build --R 0.15 --out build/allayer            # stages R,2R,4R,8R x 30 min, corpus sized to the schedule
    python3 jmeter/allayer_workload.py pilot --out build/allayer_pilot               # resident-only ramp to find where KV binds (12 min)
    python3 jmeter/allayer_workload.py check --out build/allayer                     # corpus lasts the whole run? schedule identical? (exit 1 if not)

Files written (identical for both modes; the SAME files are replayed, so offered load is identical by construction):
  corpus.jsonl    one distinct prompt per scheduled arrival: {id, cls, domain, in_tokens_target, in_tokens_est, max_tokens, prompt}
  schedule.tsv    idx <TAB> t_offset_s <TAB> stage <TAB> id      (Poisson arrivals, seeded; stage boundaries at multiples of --stage-s)
  quality.jsonl   the scored set: 40 short fixed questions + needle-in-haystack questions at 4k/8k/16k/32k context (exact-match answers)
  workload.json   parameters, class mix, token totals, sufficiency numbers
Prompts are synthetic (templated paragraphs from the five domains + one fixed question); they exercise routing diversity but are not real documents.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workload as W      # noqa: E402
import benchlib as B      # noqa: E402

# (name, weight, input tokens lo-hi, output tokens lo-hi).  Mean input ~ 6.5k, mean max output ~ 600; the decode-heavy tail is what holds KV.
CLASSES = [
    ("chat",     0.35, (400, 3000),    (128, 512)),
    ("doc_qa",   0.25, (6000, 10000),  (128, 400)),
    ("long_doc", 0.15, (12000, 20000), (256, 768)),
    ("xl_doc",   0.05, (24000, 31000), (256, 1024)),
    ("gen_long", 0.20, (500, 2500),    (1024, 2048)),
]
# long-context mix for the VRAM-to-compute experiment: every request holds ~10-30k tokens of KV for tens of seconds, so KV capacity (not arrivals alone) can bind
MIXES = {"standard": CLASSES,
         "longctx": [("doc_qa", 0.45, (8000, 12000), (128, 400)), ("long_doc", 0.45, (12000, 20000), (256, 768)), ("xl_doc", 0.10, (24000, 31000), (256, 1024))]}
CHARS_PER_TOKEN = 4.6          # calibrated against the real tokenizer when `tokenizers` + tokenizer.json are available (see --tokenizer)
MAX_MODEL_LEN = 36864          # largest input (31k) + largest output (2k) + chat template, with margin


class Counter:
    def __init__(self, tok_path=None):
        self.tok = None
        if tok_path:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(tok_path)

    def n(self, text):
        return len(self.tok.encode(text).ids) if self.tok else int(len(text) / CHARS_PER_TOKEN)


def paragraphs(dom, rng, target_tokens, counter):
    d = W.DOMAINS[dom]
    out, n = [], 0
    while n < target_tokens:
        t, a = rng.choice(d["topics"]), rng.choice(d["aspects"])
        p = " ".join(W.fmt(c, t, a, rng) for c in rng.sample(d["contexts"], k=rng.randint(3, 6)))
        p = f"[{rng.randrange(10**6):06d}] {W.cap(t)}. {p}"                 # unique tag: no two documents share paragraphs verbatim
        out.append(p)
        n += counter.n(p)
    return "\n\n".join(out)


def make_prompt(i, cls, in_rng, out_rng, rng, counter):
    dom = rng.choice(sorted(W.DOMAINS))
    tin, tout = rng.randint(*in_rng), rng.randint(*out_rng)
    body = paragraphs(dom, rng, max(50, tin - 120), counter)
    q = rng.choice(["Summarise the main points of the text above in a structured memo.", "List the key trade-offs mentioned above and give a recommendation.",
                    "Write a detailed analysis of the text above, with headings, covering background, options and next steps."])
    text = f"Read the following material.\n\n{body}\n\nTask: {q}"
    return {"id": f"{cls}-{i:06d}", "cls": cls, "domain": dom, "in_tokens_target": tin, "in_tokens_est": counter.n(text), "max_tokens": tout, "prompt": text}


def arrival_times(rates, stage_s, rng):
    """Seeded Poisson arrivals per stage; returns [(t, stage_idx)]."""
    out = []
    for si, r in enumerate(rates):
        t, end = si * stage_s, (si + 1) * stage_s
        while True:
            t += rng.expovariate(r)
            if t >= end:
                break
            out.append((round(t, 3), si))
    return out


def needle_items(rng, counter):
    """Needle-in-haystack: a fixed fact placed at a random depth of a 4k/8k/16k/32k-token document; exact-match answer. 3 depths x 4 lengths."""
    items = []
    for ctx in (4000, 8000, 16000, 30000):
        for depth in (0.1, 0.5, 0.9):
            code = f"{rng.randrange(10**5, 10**6)}"
            dom = rng.choice(sorted(W.DOMAINS))
            body = paragraphs(dom, rng, ctx, counter).split("\n\n")
            pos = int(len(body) * depth)
            body.insert(pos, f"IMPORTANT: the access code for the archive room is {code}.")
            text = "Read the following material.\n\n" + "\n\n".join(body) + "\n\nQuestion: What is the access code for the archive room? Answer with the digits only." + B.quality_items()[0]["text"].split("?", 1)[1]
            items.append({"id": f"needle-{ctx}-{int(depth * 100)}", "ctx_tokens": ctx, "prompt": text, "answer": code, "max_tokens": 1024})
    return items


def cmd_build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counter = Counter(a.tokenizer)
    rates = [a.R * m for m in (1, 2, 4, 8)]
    sched = arrival_times(rates, a.stage_s, random.Random(a.seed))
    rng = random.Random(a.seed + 1)
    weights = [c[1] for c in CLASSES]
    corpus, tot_in, tot_out = [], 0, 0
    for i in range(len(sched)):
        name, _, ir, orng = rng.choices(CLASSES, weights)[0]
        row = make_prompt(i, name, ir, orng, rng, counter)
        corpus.append(row)
        tot_in += row["in_tokens_est"]
        tot_out += row["max_tokens"]
    with open(out / "corpus.jsonl", "w") as f:
        for r in corpus:
            f.write(json.dumps(r) + "\n")
    with open(out / "schedule.tsv", "w") as f:
        for (t, si), r in zip(sched, corpus):
            f.write(f"{r['id'].split('-')[-1]}\t{t}\t{si}\t{r['id']}\n")
    qr = random.Random(a.seed + 2)
    with open(out / "quality.jsonl", "w") as f:
        for it in B.quality_items():                                   # the same 40 questions every earlier run used; graded by benchlib.grade
            f.write(json.dumps({"id": it["id"], "prompt": it["text"], "answer": it["expected"], "max_tokens": 1024, "ctx_tokens": 0}) + "\n")
        for it in needle_items(qr, counter):
            f.write(json.dumps(it) + "\n")
    info = {"seed": a.seed, "R_req_per_s": a.R, "stage_rates": rates, "stage_s": a.stage_s, "arrivals": len(sched),
            "arrivals_per_stage": [sum(1 for _, s in sched if s == i) for i in range(4)], "distinct_prompts": len({r["prompt"] for r in corpus}),
            "mean_in_tokens_est": round(tot_in / max(1, len(corpus))), "mean_max_out_tokens": round(tot_out / max(1, len(corpus))),
            "offered_in_tok_per_s_by_stage": [round(r * tot_in / max(1, len(corpus))) for r in rates],
            "class_mix": {c[0]: sum(1 for r in corpus if r["cls"] == c[0]) for c in CLASSES}, "max_model_len_needed": MAX_MODEL_LEN,
            "exact_token_counts": counter.tok is not None, "corpus_bytes": (out / "corpus.jsonl").stat().st_size,
            "corpus_sha256": hashlib.sha256((out / "corpus.jsonl").read_bytes()).hexdigest(),
            "schedule_sha256": hashlib.sha256((out / "schedule.tsv").read_bytes()).hexdigest()}
    (out / "workload.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return cmd_check(a)


def cmd_pilot(a):
    """Resident-only ramp: rates ladder, 90 s per rung. The pilot's job is to find the rate at which KV usage / queueing / SLO first bind."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counter = Counter(a.tokenizer)
    ladder = [float(x) for x in a.ladder.split(",")]
    sched = arrival_times(ladder, a.rung_s, random.Random(a.seed + 7))
    rng = random.Random(a.seed + 8)
    with open(out / "corpus.jsonl", "w") as fc, open(out / "schedule.tsv", "w") as fs:
        for i, (t, si) in enumerate(sched):
            classes = MIXES[a.mix]
            name, _, ir, orng = rng.choices(classes, [c[1] for c in classes])[0]
            row = make_prompt(i, name, ir, orng, rng, counter)
            fc.write(json.dumps(row) + "\n")
            fs.write(f"{i}\t{t}\t{si}\t{row['id']}\n")
    print(f"pilot: ladder {ladder} req/s x {a.rung_s}s -> {len(sched)} arrivals ({sum(1 for _ in open(out / 'corpus.jsonl'))} prompts)")
    return 0


def cmd_quality(a):
    """Only the scored set (the same 40 fixed questions + needles as `build`), for runs that replay a pilot ladder."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counter, qr = Counter(a.tokenizer), random.Random(a.seed + 2)
    with open(out / "quality.jsonl", "w") as f:
        for it in B.quality_items():
            f.write(json.dumps({"id": it["id"], "prompt": it["text"], "answer": it["expected"], "max_tokens": 1024, "ctx_tokens": 0}) + "\n")
        for it in needle_items(qr, counter):
            f.write(json.dumps(it) + "\n")
    print(f"quality set: {sum(1 for _ in open(out / 'quality.jsonl'))} items")
    return 0


def write_flat(corpus_path, rate, seconds, out_sched, seed, offset_ids=0):
    """Constant-rate schedule over the FIRST prompts of an existing corpus (used for the diagnostic and the pilot's lowest-rate check)."""
    ids = [json.loads(l)["id"] for l in open(corpus_path)]
    ts = arrival_times([rate], seconds, random.Random(seed))
    if len(ts) > len(ids) - offset_ids:
        raise SystemExit(f"corpus has {len(ids) - offset_ids} prompts but the flat schedule needs {len(ts)}")
    with open(out_sched, "w") as f:
        for i, (t, _) in enumerate(ts):
            f.write(f"{i}\t{t}\t0\t{ids[offset_ids + i]}\n")
    return len(ts)


def cmd_check(a):
    out = Path(a.out)
    info = json.loads((out / "workload.json").read_text())
    ids = [json.loads(l)["id"] for l in open(out / "corpus.jsonl")]
    sched = [l.rstrip("\n").split("\t") for l in open(out / "schedule.tsv")]
    ts = [float(r[1]) for r in sched]
    total = 4 * info["stage_s"]
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    print("\ncorpus / schedule sufficiency")
    chk("one distinct prompt per scheduled arrival (no reuse inside a run)", len(ids) == len(set(ids)) == len(sched) == info["distinct_prompts"], f"{len(ids)} prompts, {len(sched)} arrivals")
    chk("arrivals are time-ordered and span the full run", ts == sorted(ts) and ts[-1] > total - 60, f"last arrival {ts[-1]:.0f}s of {total}s")
    chk("every stage has arrivals", all(n > 0 for n in info["arrivals_per_stage"]), str(info["arrivals_per_stage"]))
    chk("stage ratios ~ 1:2:4:8", all(abs(info["arrivals_per_stage"][i] / max(1, info["arrivals_per_stage"][0]) - m) / m < 0.35 for i, m in enumerate((1, 2, 4, 8))))
    chk("largest prompt + output fits max_model_len", max(json.loads(l)["in_tokens_est"] + json.loads(l)["max_tokens"] for l in open(out / "corpus.jsonl")) < MAX_MODEL_LEN)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "pilot", "check", "flat", "quality"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--R", type=float, default=0.15, help="base arrival rate, requests/s (set from the resident pilot)")
    ap.add_argument("--stage-s", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--tokenizer", help="path to the model's tokenizer.json for exact token counts")
    ap.add_argument("--ladder", default="0.1,0.2,0.4,0.8,1.6,3.2")
    ap.add_argument("--rung-s", type=int, default=90)
    ap.add_argument("--mix", default="standard", choices=["standard", "longctx"], help="class mix of the pilot corpus")
    ap.add_argument("--flat", help="(with cmd 'flat') existing corpus.jsonl")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--seconds", type=int, default=300)
    a = ap.parse_args()
    if a.cmd == "flat":
        n = write_flat(a.flat, a.rate, a.seconds, a.out, a.seed)
        print(f"flat schedule: {n} arrivals at {a.rate}/s for {a.seconds}s -> {a.out}")
        return 0
    return {"build": cmd_build, "pilot": cmd_pilot, "check": cmd_check, "quality": cmd_quality}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
