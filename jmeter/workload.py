#!/usr/bin/env python3
"""Seeded multi-domain prompt corpus + phase builders for the expert-cache experiments (stdlib only).

Five domains (the fifth is the unseen-domain control):
  tech_gpu     Technology and GPU infrastructure
  travel       Leisure travel and tourism
  finance      Finance and business analysis
  health_bio   Healthcare and biology
  humanities   History, literature and philosophy  <- control: no calibration signal is expected to transfer

Leakage control
  * every domain has two DISJOINT topic sets: `cal` (used only to measure expert frequencies for the preload arm)
    and `eval` (the held-out workload). The same topic never appears in both.
  * every prompt text is unique (hash-checked), and no two prompts share their first PREFIX_CHARS characters, so a
    run cannot be accidentally benchmarking prefix reuse. (vLLM prefix caching is also OFF in every mode.)
  * the whole corpus is a pure function of the seed: same seed -> byte-identical prompts.jsonl (sha256 recorded).

CLI
  python3 workload.py generate --seed 20260101 --cal 60 --eval 600 --out data
  python3 workload.py check    --data data
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

PREFIX_CHARS = 100          # no two prompts may share their first 100 characters (~20 tokens > one 16-token KV block)

# --------------------------------------------------------------------------------------------- corpus content
DOMAINS = {
    "tech_gpu": dict(
        title="Technology and GPU infrastructure",
        topics=[
            "serving a 35B mixture-of-experts model on a single L40S GPU", "choosing between NVLink and PCIe for multi-GPU training",
            "tuning CUDA kernels for memory-bound workloads", "continuous batching in LLM inference servers",
            "quantizing a language model to INT4 with grouped scales", "building a Kubernetes cluster with GPU nodes",
            "profiling a PyTorch training loop with Nsight", "running vector search over a billion embeddings",
            "designing a retry policy for a distributed message queue", "migrating a monolith to event-driven microservices",
            "choosing a database for time-series telemetry", "securing a CI/CD pipeline against supply-chain attacks",
            "comparing Rust and Go for network services", "reducing cold-start latency in serverless functions",
            "operating a Postgres replica set with automated failover", "sharding a key-value store across regions",
            "writing a reproducible Dockerfile for machine-learning workloads", "benchmarking an HTTP load balancer",
            "scheduling batch jobs on spot instances", "monitoring GPU utilisation and thermal throttling",
            "implementing zero-downtime database migrations", "evaluating RISC-V servers against ARM for cloud workloads",
            "compressing logs with columnar storage formats", "designing an API rate limiter",
            "training a small language model from scratch on a budget", "mixed-precision training with bfloat16",
            "tensor parallelism versus pipeline parallelism", "KV-cache memory management in transformer decoding",
            "speculative decoding for faster text generation", "building an observability stack with OpenTelemetry",
            "running WebAssembly workloads at the edge", "hardening a Linux server with SELinux",
            "choosing between Kafka and Pulsar for streaming", "debugging memory leaks in a long-running Python service",
            "using eBPF to trace network latency", "planning capacity for an inference cluster",
            "testing infrastructure code with policy-as-code", "designing a feature store for machine learning",
            "optimising data loaders for GPU training", "implementing end-to-end encryption in a chat application",
            "setting up a private package registry", "comparing object storage and block storage for model weights",
            "building a recommendation service with embeddings", "detecting data drift in a production model",
            "choosing a message format: Protobuf, Avro or JSON", "reducing build times in a large monorepo",
            "deploying a model gateway with canary releases", "designing a multi-tenant SaaS architecture",
        ],
        aspects=["latency", "throughput", "memory bandwidth", "cost per request", "failure modes", "observability",
                 "security posture", "scalability limits", "developer ergonomics", "operational burden", "vendor lock-in",
                 "numerical precision", "cache behaviour", "network overhead", "power and thermals", "upgrade path",
                 "benchmark methodology", "tail latency", "resource contention", "reproducibility", "debuggability",
                 "capacity planning", "licensing", "migration risk"],
        contexts=[
            "The team runs a small production service and has about two engineers available to maintain it.",
            "Recent load tests showed that {a} degrades sharply once traffic doubles.",
            "Management wants a decision this quarter and has asked for a clear comparison of alternatives.",
            "An earlier prototype worked on a laptop but behaved very differently on the cloud hardware.",
            "The existing system logs everything, but nobody has looked at the dashboards in months.",
            "A previous incident was traced back to an assumption about {a} that was never validated.",
            "The workload is bursty, with long idle periods followed by spikes that last a few minutes.",
            "Budget is limited, so the solution should avoid long-term commitments or large upfront spending.",
            "Several engineers disagree about whether the added complexity is worth the expected gain in {a}.",
            "Compliance requirements limit which regions and vendors can be used.",
            "The code base mixes Python and C++ and has uneven test coverage.",
            "Measurements so far are noisy, and it is unclear which numbers can be trusted.",
        ]),
    "travel": dict(
        title="Leisure travel and tourism",
        topics=[
            "a five-day trip to Lisbon", "island hopping in the Greek Cyclades", "a family road trip through the American Southwest",
            "backpacking across Vietnam from north to south", "a honeymoon on the Amalfi Coast", "a week of hiking in the Dolomites",
            "a winter getaway to Hokkaido for skiing", "a food-focused weekend in Mexico City", "a safari in Kenya's Maasai Mara",
            "a rail journey through Switzerland", "a solo trip around Iceland's ring road", "a beach week in the Algarve",
            "exploring temples and gardens in Kyoto", "a long weekend in Prague in December", "cruising the Norwegian fjords",
            "a trip to Patagonia in the shoulder season", "a city break in Istanbul", "a cycling holiday in the Netherlands",
            "a wine-country trip to Mendoza", "exploring the national parks of Utah", "a two-week itinerary through Morocco",
            "a stay in a Bali villa with day trips", "a ski week in the French Alps", "a Caribbean sailing charter",
            "a spring visit to the cherry blossoms in Japan", "a budget tour of the Balkans", "a Scottish Highlands road trip",
            "a diving holiday in the Maldives", "a cultural tour of Rajasthan", "a family week at a Florida theme park resort",
            "a stopover in Singapore", "camping in Banff and Jasper", "a New Zealand campervan trip", "a weekend in Barcelona",
            "a slow-travel month in Tuscany", "a river cruise on the Danube", "a Northern Lights trip to Tromsø",
            "a Peruvian trek to Machu Picchu", "a coastal drive along Portugal's Silver Coast", "a luxury spa retreat in Austria",
            "a trip to Cape Town and the Garden Route", "a Tokyo-to-Osaka rail itinerary", "an all-inclusive week in Cancún",
            "a Croatian island sailing week", "a road trip along the Pacific Coast Highway", "a week in the Canadian Rockies",
            "a Seoul and Busan food tour", "a Sicilian summer holiday",
        ],
        aspects=["budget", "best season to go", "getting around", "where to stay", "packing list", "travel insurance",
                 "booking order", "pacing the days", "local food", "avoiding crowds", "visa and paperwork", "accessibility",
                 "travelling with children", "safety and scams", "currency and payments", "weather risks", "day trips",
                 "off-the-beaten-path stops", "luggage limits", "connectivity and SIM cards", "tipping etiquette",
                 "booking flexibility", "sustainable travel choices", "jet lag"],
        contexts=[
            "The group is four adults who like a relaxed pace and would rather see fewer places properly.",
            "Dates are flexible by about two weeks, but flights have to be booked soon to hold the price.",
            "One traveller has limited mobility and dislikes long walks on uneven ground.",
            "Last time they over-scheduled and spent half the holiday in transit, so they want to avoid that with {a}.",
            "They enjoy local markets and small restaurants more than famous attractions.",
            "The total budget is fixed, and anything that reduces surprise costs around {a} is welcome.",
            "Two of them have never travelled outside their home country before.",
            "They have a rental car for part of the trip but would rather not drive in big cities.",
            "A friend recommended going in peak season, but they are worried about queues and prices.",
            "They want a mix of one memorable splurge and otherwise sensible, modest choices.",
            "Evenings should stay free for wandering, so day plans should end by late afternoon.",
            "They keep a shared notes document and want a plan that is easy to adjust on the go.",
        ]),
    "finance": dict(
        title="Finance and business analysis",
        topics=[
            "valuing a software-as-a-service company with negative free cash flow", "building a 13-week cash-flow forecast for a retailer",
            "reading a bank's net interest margin", "interpreting yield-curve inversion", "unit economics of a subscription business",
            "choosing between debt and equity to fund expansion", "analysing churn in a B2B product", "hedging currency exposure for an exporter",
            "reviewing a startup's cap table before a Series A", "comparing index funds and actively managed funds",
            "stress-testing a loan portfolio", "pricing strategy for a new consumer product", "understanding working-capital cycles",
            "building a discounted cash-flow model", "evaluating a leveraged buyout", "interpreting a company's segment reporting",
            "managing concentration risk in an investment portfolio", "forecasting demand for a seasonal business",
            "assessing customer-acquisition cost against lifetime value", "reading the cash-flow statement of an airline",
            "constructing a bond ladder for retirement income", "analysing a merger's expected synergies",
            "pricing an option with the Black-Scholes model", "budgeting for a nonprofit with restricted grants",
            "evaluating a real-estate investment trust", "understanding inflation's effect on corporate margins",
            "negotiating payment terms with suppliers", "choosing KPIs for a marketplace startup", "rebalancing a portfolio after a rate change",
            "assessing the credit risk of a mid-sized manufacturer", "reading earnings-call transcripts for signals",
            "setting up a pricing experiment for an e-commerce site", "valuing intellectual property in an acquisition",
            "interpreting the price-to-earnings ratio across sectors", "managing treasury for a multinational",
            "analysing the effect of tariffs on a supply chain", "financial planning for a small family business",
            "evaluating a franchise opportunity", "understanding private-credit funds", "constructing a sensitivity analysis for a project",
            "assessing an insurance company's combined ratio", "building a board-level financial dashboard",
            "tax considerations in structuring a cross-border sale", "comparing leasing and buying equipment",
            "evaluating a company's capital-allocation record", "forecasting revenue for a new market entry",
            "analysing a retailer's inventory turnover", "assessing the risks in a venture-debt facility",
        ],
        aspects=["margin of safety", "downside scenarios", "key assumptions", "discount rate choice", "liquidity", "leverage",
                 "tax treatment", "sensitivity to interest rates", "comparable companies", "data quality", "timing of cash flows",
                 "covenants", "regulatory constraints", "seasonality", "customer concentration", "exit options",
                 "accounting policy choices", "scenario planning", "benchmarking", "governance", "reporting cadence",
                 "currency effects", "cost structure", "risk-adjusted returns"],
        contexts=[
            "The finance lead has only partial data and needs a defensible answer for the next board meeting.",
            "Last quarter's forecast missed by a wide margin, mostly because of assumptions about {a}.",
            "The company is profitable on paper but struggles with cash because customers pay slowly.",
            "An investor has asked pointed questions about {a} and wants numbers rather than narrative.",
            "Rates have moved sharply, so older planning assumptions may no longer hold.",
            "The team uses spreadsheets with many manual steps and worries about silent errors.",
            "Two business units report the same metric differently, which complicates any comparison.",
            "Management is optimistic, while the audit committee wants a conservative view.",
            "There is a deadline in three weeks, and the analysis must be explainable to non-specialists.",
            "A competitor recently changed its pricing, which may shift the baseline.",
            "The decision is hard to reverse once capital is committed.",
            "Historical data covers only two full years and includes an unusual disruption.",
        ]),
    "health_bio": dict(
        title="Healthcare and biology",
        topics=[
            "how CRISPR base editing differs from classic Cas9 cutting", "the role of the gut microbiome in immunity",
            "managing type 2 diabetes with lifestyle changes", "how mRNA vaccines train the immune system",
            "interpreting a complete blood count", "antibiotic resistance and stewardship in hospitals",
            "the biology of sleep and circadian rhythms", "how the heart's conduction system generates a rhythm",
            "protein folding and misfolding diseases", "triage decisions in an emergency department", "how statins lower cholesterol",
            "cell signalling through G-protein-coupled receptors", "the stages of wound healing", "photosynthesis in C3 versus C4 plants",
            "genetic counselling for hereditary cancer risk", "how the kidney regulates blood pressure", "the epidemiology of seasonal influenza",
            "mitochondrial function and ageing", "designing a clinical trial for a new analgesic", "reading a chest X-ray systematically",
            "the physiology of high-altitude acclimatisation", "how monoclonal antibodies are engineered", "managing asthma in children",
            "the microbiome of the skin", "neuroplasticity after stroke", "how insulin and glucagon balance blood sugar",
            "the immune response to a bacterial infection", "enzyme kinetics and inhibitors", "palliative-care communication with families",
            "how sequencing technologies detect tumour mutations", "the ethics of gene therapy trials", "nutrition for older adults",
            "how antiviral drugs interrupt viral replication", "bone remodelling and osteoporosis", "measuring blood pressure correctly",
            "the genetics of lactose tolerance", "how the retina converts light into signals", "post-operative pain management",
            "the ecology of coral reefs and bleaching", "stem cells and tissue regeneration", "vaccination schedules in infancy",
            "the role of inflammation in heart disease", "how the liver metabolises drugs", "diagnosing anaemia and its causes",
            "synaptic transmission and neurotransmitters", "mental-health screening in primary care", "the evolution of antibiotic-producing bacteria",
            "telemedicine for chronic disease follow-up",
        ],
        aspects=["underlying mechanism", "typical symptoms", "risk factors", "diagnostic tests", "treatment options", "side effects",
                 "prevention", "evidence quality", "patient communication", "long-term outcomes", "ethical considerations",
                 "common misconceptions", "differences between children and adults", "genetic factors", "environmental influences",
                 "experimental methods", "cost and access to care", "monitoring over time", "interactions with other conditions",
                 "emerging research", "regulatory approval", "population-level impact", "lifestyle factors", "when to seek urgent care"],
        contexts=[
            "The explanation is meant for first-year health-science students who know basic biology.",
            "A patient asked about {a} and was confused by conflicting information online.",
            "The clinic has limited equipment, so the answer should respect what is realistically available.",
            "A recent review changed some recommendations, and staff want to understand why.",
            "The audience includes nurses, pharmacists and a few trainee doctors with different backgrounds.",
            "Previous teaching focused on memorising facts, and learners now want the reasoning behind {a}.",
            "Evidence is mixed, and some studies disagree about how large the effect really is.",
            "The case involves an older patient with several other conditions and a long medication list.",
            "Ethics reviewers asked how participants will be informed about uncertainty around {a}.",
            "The laboratory has a standard protocol, but results vary between technicians.",
            "Time is short, so the summary has to be accurate without being exhaustive.",
            "Terminology should be explained when first used, since not everyone shares the same vocabulary.",
        ]),
    "humanities": dict(
        title="History, literature and philosophy (unseen-domain control)",
        topics=[
            "the causes of the fall of the Western Roman Empire", "interpreting Hamlet's delay", "the Enlightenment's influence on modern constitutions",
            "Kant's categorical imperative", "the Industrial Revolution's effect on family life", "narrative voice in Jane Austen's novels",
            "the role of the printing press in the Reformation", "Stoicism as a practical philosophy", "the Harlem Renaissance and its writers",
            "how Greek tragedy used the chorus", "the Silk Road's cultural exchanges", "existentialism in postwar French literature",
            "the Meiji Restoration and modernisation", "magical realism in Latin American fiction", "Plato's allegory of the cave",
            "the causes of the First World War", "the Mughal Empire's administration", "Dostoevsky's treatment of guilt and redemption",
            "the history of the Byzantine Empire", "symbolism in Moby-Dick", "utilitarianism and its critics", "the abolition movement in Britain",
            "the origins of the novel as a form", "Confucian ideas about governance", "the Renaissance patronage system",
            "feminist literary criticism", "the Cold War's cultural battlegrounds", "the Epic of Gilgamesh as an early text",
            "Nietzsche's critique of morality", "the French Revolution's radical phase", "the oral tradition in West African storytelling",
            "Virginia Woolf's stream of consciousness", "the Ottoman millet system", "the philosophy of language after Wittgenstein",
            "Viking trade and settlement", "romanticism's reaction to industrialisation", "the decipherment of Egyptian hieroglyphs",
            "the American Civil Rights Movement's strategies", "medieval monasteries as centres of learning", "translation and its limits in poetry",
            "the Haitian Revolution", "Aristotle's account of friendship", "the Scottish Enlightenment", "ancient Mesopotamian law codes",
            "postcolonial readings of Heart of Darkness", "the history of public libraries", "Buddhist ideas about the self",
            "the Weimar Republic's cultural flowering",
        ],
        aspects=["primary sources", "historical context", "competing interpretations", "long-term consequences", "key figures",
                 "ethical questions", "literary technique", "social structure", "economic background", "religious influences",
                 "scholarly debate", "modern relevance", "common simplifications", "chronology", "geography", "gender and class",
                 "language and translation", "influence on later writers", "evidence and its limits", "propaganda and memory",
                 "political structure", "material culture", "philosophical assumptions", "reception over time"],
        contexts=[
            "The essay is for an undergraduate seminar that rewards clear argument over long summary.",
            "Sources disagree, and the writer wants to treat {a} fairly rather than pick a side too early.",
            "The audience knows the broad outline but has never read the key texts closely.",
            "A reading group stalled on {a} and wants a way to restart the conversation.",
            "The word limit is tight, so each paragraph has to earn its place.",
            "Most popular accounts oversimplify the period, and the writer wants to correct that without being pedantic.",
            "A museum is preparing a short wall text and needs plain, accurate language.",
            "The discussion should connect the past to a present-day question without forcing the comparison.",
            "Students tend to confuse cause and correlation when they write about {a}.",
            "A translator is deciding how much of the original ambiguity to preserve.",
            "The debate has changed over the last few decades as new archives became available.",
            "A podcast host wants a lively but careful explanation for a general audience.",
        ]),
}

SHORT_FRAMES = [
    "{T}: what is the single most important trade-off concerning {a}, and how would you weigh it?",
    "Explain {a} in the context of {t} to a smart newcomer, in about {n} words.",
    "Give me a checklist for {t}, paying special attention to {a}.",
    "What do people usually get wrong about {a} when {t} is the topic? Answer in plain language.",
    "Considering {a}, outline a sensible plan for {t} in {k} steps.",
    "{T} comes with several risks. Rank the top {k} and explain how {a} changes the ranking.",
    "A colleague asked me about {t}. Draft a short reply that covers {a} without jargon.",
    "Compare two reasonable approaches to {t}, focusing on {a}.",
    "How would an expert and a beginner differ in how they think about {a} for {t}?",
    "Summarise the main arguments for and against a cautious approach to {t}, especially on {a}.",
    "Write a brief FAQ (about {k} questions) on {t} that touches on {a}.",
    "What questions should I ask before committing to {t}, if {a} matters most to me?",
    "If I only had an hour to learn about {t}, what should I read or do first about {a}?",
    "Describe a realistic mistake someone could make with {a} while {t}, and how to avoid it.",
    "Give a balanced overview of {t} that treats {a} as the central concern, in under {n} words.",
    "In the context of {t}, how does {a} interact with the other main considerations?",
    "Draft talking points for a meeting about {t}, with a section on {a}.",
    "Which common assumptions about {a} deserve more scepticism when thinking about {t}?",
    "Teach me {t} through one worked example that highlights {a}.",
    "List {k} questions a thoughtful sceptic might raise about {a} in relation to {t}, and answer each briefly.",
    "What would change your mind about the usual advice on {t}, particularly regarding {a}?",
    "Explain the history behind {a} as it relates to {t}, briefly and accurately.",
]
LONG_TASKS = [
    "Task: write a structured briefing (about {n} words) with a short recommendation, the main considerations, and the open questions that remain, giving {a} extra weight.",
    "Task: respond with a numbered analysis that separates what is well established from what is uncertain, and end with a concise recommendation about {t}.",
    "Task: produce a balanced memo with headings for background, options, trade-offs and next steps, taking particular care over {a}.",
    "Task: first restate the problem in your own words, then discuss {k} possible approaches, then recommend one and explain what could make that recommendation wrong.",
    "Task: write an explanation suitable for a mixed audience, define any technical terms when first used, and close with {k} practical takeaways about {a}.",
    "Task: identify the hidden assumptions in the situation above, test each one against {a}, and propose how to check the ones that matter most.",
    "Task: draft a short decision record covering context, decision, alternatives considered and consequences, with {a} as the deciding factor.",
    "Task: give a candid assessment of what is likely to go well and what is likely to go badly, then suggest a plan for the first two weeks.",
]


def cap(s):
    return s[0].upper() + s[1:]


def fmt(template, t, a, rng):
    return template.format(t=t, T=cap(t), a=a, A=cap(a), n=rng.choice([60, 80, 100, 120, 150]), k=rng.choice([3, 4, 5, 6]))


def split_topics(topics):
    cal = [t for i, t in enumerate(topics) if i % 4 == 0]
    ev = [t for i, t in enumerate(topics) if i % 4 != 0]
    assert not set(cal) & set(ev)
    return cal, ev


def make_prompt(dom, topics, rng):
    d = DOMAINS[dom]
    t, a = rng.choice(topics), rng.choice(d["aspects"])
    if rng.random() < 0.45:                                       # long: topic sentence + 3-5 context sentences + task
        ctx = [fmt(c, t, a, rng) for c in rng.sample(d["contexts"], k=rng.randint(3, 5))]
        text = f"{cap(t)}. " + " ".join(ctx) + " " + fmt(rng.choice(LONG_TASKS), t, a, rng)
        length = "long"
    else:
        text = fmt(rng.choice(SHORT_FRAMES), t, a, rng)
        length = "short"
    return text, length, t, a


def generate(seed, n_cal, n_eval, out_dir):
    rng = random.Random(seed)
    rows, seen_prefix, seen_text = [], set(), set()
    for dom, d in DOMAINS.items():
        cal_t, eval_t = split_topics(d["topics"])
        for split, topics, n in (("cal", cal_t, n_cal), ("eval", eval_t, n_eval)):
            made, tries = 0, 0
            while made < n:
                tries += 1
                if tries > n * 400:
                    raise RuntimeError(f"cannot make {n} distinct {dom}/{split} prompts; add topics or frames")
                text, length, t, a = make_prompt(dom, topics, rng)
                key = text[:PREFIX_CHARS]
                if text in seen_text or key in seen_prefix:
                    continue
                seen_text.add(text)
                seen_prefix.add(key)
                made += 1
                rows.append({"id": f"{dom}-{split}-{made:04d}", "domain": dom, "split": split, "length": length,
                             "topic": t, "aspect": a, "words": len(text.split()), "text": text})
    # a fixed shuffle inside each (domain, split) so consecutive prompts do not share a topic
    out = []
    for dom in DOMAINS:
        for split in ("cal", "eval"):
            part = [r for r in rows if r["domain"] == dom and r["split"] == split]
            rng.shuffle(part)
            out.extend(part)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in out)
    (out_dir / "prompts.jsonl").write_text(body)
    meta = summarize(out)
    meta.update(seed=seed, sha256=hashlib.sha256(body.encode()).hexdigest(), prefix_chars=PREFIX_CHARS,
                domains={k: v["title"] for k, v in DOMAINS.items()})
    (out_dir / "prompts_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def summarize(rows):
    m = {"total": len(rows), "by_domain_split": {}, "words": {}}
    for r in rows:
        k = f"{r['domain']}/{r['split']}"
        m["by_domain_split"].setdefault(k, {"n": 0, "short": 0, "long": 0})
        m["by_domain_split"][k]["n"] += 1
        m["by_domain_split"][k][r["length"]] += 1
    for length in ("short", "long"):
        w = sorted(r["words"] for r in rows if r["length"] == length)
        if w:
            m["words"][length] = {"min": w[0], "median": w[len(w) // 2], "max": w[-1]}
    return m


def load(data_dir="data"):
    return [json.loads(l) for l in (Path(data_dir) / "prompts.jsonl").read_text().splitlines() if l.strip()]


def check(data_dir="data"):
    rows = load(data_dir)
    texts = [r["text"] for r in rows]
    assert len(set(texts)) == len(texts), "duplicate prompt text"
    assert len({t[:PREFIX_CHARS] for t in texts}) == len(texts), f"two prompts share their first {PREFIX_CHARS} chars"
    for dom in DOMAINS:
        cal = {r["topic"] for r in rows if r["domain"] == dom and r["split"] == "cal"}
        ev = {r["topic"] for r in rows if r["domain"] == dom and r["split"] == "eval"}
        assert not cal & ev, f"calibration/eval topic leakage in {dom}: {cal & ev}"
    return summarize(rows)


# --------------------------------------------------------------------------------------------- phase builders
class Pool:
    """Hands out distinct prompts: a cursor per (domain, split, length) so no prompt is reused inside a campaign.
    When a pool is exhausted (sustained runs) it wraps and the wrap count is reported."""

    def __init__(self, rows, seed=0):
        self.by = {}
        for r in rows:
            self.by.setdefault((r["domain"], r["split"]), []).append(r)
        self.cursor, self.wraps, self.rng = {}, 0, random.Random(seed)

    def take(self, domain, split, n, length="mixed"):
        items = [r for r in self.by[(domain, split)] if length == "mixed" or r["length"] == length]
        k = (domain, split, length)
        out = []
        for _ in range(n):
            i = self.cursor.get(k, 0)
            if i >= len(items):
                i, self.wraps = 0, self.wraps + 1
            out.append(items[i])
            self.cursor[k] = i + 1
        return out


def order_rows(per_domain, order, seed):
    """per_domain: {domain: [rows]} -> one sequence. sequential = domain blocks; interleaved = round-robin; shuffled = seeded."""
    if order == "sequential":
        seq = [r for rows in per_domain.values() for r in rows]
    elif order == "interleaved":
        seq, lists = [], [list(v) for v in per_domain.values()]
        while any(lists):
            for l in lists:
                if l:
                    seq.append(l.pop(0))
    elif order == "shuffled":
        seq = [r for rows in per_domain.values() for r in rows]
        random.Random(seed).shuffle(seq)
    else:
        raise ValueError(order)
    return seq


def write_phase_tsv(path, rows, phase):
    """Columns read by the JMX CSV Data Set: seq, prompt_id, domain, split, length_class, phase, prompt_json."""
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            f.write("\t".join([str(i), r["id"], r["domain"], r["split"], r["length"], phase, json.dumps(r["text"], ensure_ascii=True)]) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "check"])
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--cal", type=int, default=60, help="calibration prompts per domain")
    ap.add_argument("--eval", type=int, default=600, help="held-out prompts per domain")
    ap.add_argument("--out", default="data")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    if a.cmd == "generate":
        m = generate(a.seed, a.cal, a.eval, a.out)
        check(a.out)
        print(json.dumps(m, indent=1))
    else:
        print(json.dumps(check(a.data), indent=1))
    sys.exit(0)
