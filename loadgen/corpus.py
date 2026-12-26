"""Seeded, reusable prompt corpus: 5 categories x 30 prompts (10 templates x 3 seeded variants).

build(seed) is deterministic: same seed -> byte-identical corpus. Prompt 0 of each category
starts with the exact example sentence from the brief.
"""
import hashlib
import json
import random

CATEGORIES = ["kubernetes", "python", "sql", "summarization", "reasoning"]
LABELS = {
    "kubernetes": "Kubernetes troubleshooting",
    "python": "Python debugging",
    "sql": "SQL and data engineering",
    "summarization": "Document summarization",
    "reasoning": "General reasoning",
}
APPS = ["checkout", "billing", "search-api", "ingest", "recommender", "auth", "notifier", "reports", "gateway", "scheduler"]
NS = ["prod", "staging", "payments", "data-platform", "edge", "ml-serving"]


def _pick(rng, xs):
    return xs[rng.randrange(len(xs))]


# ------------------------------------------------------------------ kubernetes
def k8s(i, v, rng):
    app, ns = _pick(rng, APPS), _pick(rng, NS)
    cpu, mem, rep = rng.choice([250, 500, 750, 1000]), rng.choice([256, 512, 1024]), rng.randint(3, 12)
    node = f"ip-10-0-{rng.randint(1, 250)}-{rng.randint(1, 250)}"
    T = [
        ("A Deployment has Pending pods after a rollout. The events show a taint and insufficient CPU. Walk me through how you'd diagnose it.",
         f"$ kubectl -n {ns} describe pod {app}-7d9f-x2k4\nEvents:\n  Warning  FailedScheduling  0/6 nodes are available: 3 node(s) had untolerated taint {{dedicated: gpu}}, 3 Insufficient cpu.\nRequests: cpu {cpu}m, memory {mem}Mi; replicas: {rep}"),
        (f"Pods of {app} in namespace {ns} restart every few minutes. Explain how to confirm and fix an OOMKilled loop.",
         f"State: Terminated Reason: OOMKilled Exit Code: 137\nLimits: memory {mem}Mi  Requests: memory {mem // 2}Mi\nRestart Count: {rep * 3}"),
        (f"A new release of {app} is stuck in ImagePullBackOff. Walk me through the checks in order.",
         f"Failed to pull image \"registry.internal/{ns}/{app}:v{rep}.4\": rpc error: code = Unknown desc = unauthorized\nImagePullSecrets: <none>"),
        (f"After a rollout, {app} pods are Running but never Ready and traffic returns 503. How do you debug the readiness probe?",
         f"Readiness probe failed: HTTP probe failed with statuscode: 503\nreadinessProbe: httpGet /ready:8080 initialDelaySeconds=2 timeoutSeconds=1; app cold start takes ~{rep * 4}s"),
        (f"A PersistentVolumeClaim for {app} stays Pending. What do you inspect and in what order?",
         f"Events: waiting for first consumer; storageclass.storage.k8s.io \"fast-ssd\" not found; zone constraint topology.kubernetes.io/zone=us-east-1{rng.choice('abc')}"),
        (f"The HorizontalPodAutoscaler for {app} does not scale despite {cpu // 10 + 85}% CPU. Diagnose it.",
         f"unable to get metrics for resource cpu: no metrics returned from resource metrics API\nMinReplicas {rep // 2 + 1} MaxReplicas {rep * 3}; metrics-server pod restarted 2 hours ago"),
        (f"Node {node} flips between Ready and NotReady and pods are evicted. How do you find the cause?",
         f"Conditions: DiskPressure True (kubelet has disk pressure), MemoryPressure False\nimagefs.available<{rng.randint(10, 15)}%; /var/lib/containerd is {rng.randint(88, 97)}% full"),
        (f"Service {app} in {ns} has no endpoints even though pods are Running. Explain how to track it down.",
         f"Selector: app={app}\nPod labels: app.kubernetes.io/name={app}, tier=backend\nEndpoints: <none>"),
        (f"Intermittent DNS timeouts from {app} pods to an external API. Walk me through isolating CoreDNS vs ndots vs conntrack.",
         f"dial tcp: lookup api.partner.example on 10.96.0.10:53: read udp i/o timeout (about {rng.randint(2, 9)}% of calls)\nresolv.conf: search {ns}.svc.cluster.local svc.cluster.local cluster.local options ndots:5"),
        (f"A rollout of {app} exceeded its progress deadline. Describe how to find why it is stuck and how to roll back safely.",
         f"Progressing False ProgressDeadlineExceeded; strategy RollingUpdate maxUnavailable=0 maxSurge=1; {rep // 2} of {rep} replicas updated; PodDisruptionBudget minAvailable={rep - 1}"),
    ]
    q, ev = T[i]
    return f"{q}\n\n{ev}"


# ---------------------------------------------------------------------- python
def py(i, v, rng):
    fn, n = _pick(rng, ["fetch_all", "sync_users", "pull_prices", "load_pages", "run_batch"]), rng.randint(20, 200)
    T = [
        ("An asyncio batch client hangs after several requests time out. Given this code, explain the bug and patch it.",
         f"async def {fn}(session, urls):\n    results = []\n    async def one(u):\n        async with session.get(u) as r:\n            return await r.json()\n    tasks = [asyncio.create_task(one(u)) for u in urls]\n    for t in tasks:\n        results.append(await t)   # {n} urls, some never answer\n    return results"),
        (f"This code leaks connections and logs 'Unclosed client session' after {n} calls. Explain and fix it.",
         f"async def {fn}(url):\n    session = aiohttp.ClientSession()\n    resp = await session.get(url)\n    return await resp.text()"),
        (f"Why does this function return stale items across calls? Explain and fix.",
         f"def {fn}(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n\nprint({fn}(1)); print({fn}(2))"),
        (f"A counter updated from {n % 8 + 4} threads ends below the expected total. Explain the race and fix it.",
         f"count = 0\ndef work():\n    global count\n    for _ in range(100000):\n        count += 1\nthreads = [threading.Thread(target=work) for _ in range({n % 8 + 4})]"),
        ("This FastAPI handler is slow and blocks every other request. Find why and fix it.",
         f"@app.get('/report')\nasync def report():\n    time.sleep(2)\n    data = requests.get('http://internal/{fn}').json()\n    return data"),
        ("These callbacks all print the same number. Explain and fix.",
         f"handlers = []\nfor i in range({n % 5 + 3}):\n    handlers.append(lambda: print(i))\nfor h in handlers: h()"),
        ("A RuntimeError appears intermittently in this loop. Explain and fix it.",
         f"cache = {{k: v for k, v in load_items({n})}}\nfor k, v in cache.items():\n    if v.expired:\n        del cache[k]"),
        ("The second pass over the data silently produces nothing. Explain why and fix it.",
         f"rows = (parse(l) for l in open('{fn}.log'))\ntotal = sum(r.size for r in rows)\nbig = [r for r in rows if r.size > {n}]"),
        ("This code deadlocks under load. Explain and fix it.",
         f"pool = ThreadPoolExecutor(max_workers={n % 4 + 2})\ndef outer(x):\n    return pool.submit(inner, x).result()\ndef inner(x):\n    return x * 2\nfutures = [pool.submit(outer, i) for i in range({n})]"),
        ("Pagination skips the last partial page. Explain the bug and fix it.",
         f"def pages(items, size={n % 7 + 3}):\n    for p in range(len(items) // size):\n        yield items[p * size:(p + 1) * size]"),
    ]
    q, code = T[i]
    return f"{q}\n\n```python\n{code}\n```"


# ------------------------------------------------------------------------- sql
def sql(i, v, rng):
    src, tgt = rng.choice([("stg_orders", "dim_orders"), ("raw_events", "fct_events"), ("stg_payments", "fct_payments"), ("raw_users", "dim_users")])
    key = rng.choice(["order_id", "event_id", "payment_id", "user_id"])
    n = rng.randint(2, 9)
    ddl = f"CREATE TABLE {src} ({key} BIGINT, status TEXT, amount NUMERIC(12,2), updated_at TIMESTAMP, batch_id INT);\nCREATE TABLE {tgt} ({key} BIGINT PRIMARY KEY, status TEXT, amount NUMERIC(12,2), updated_at TIMESTAMP);"
    T = [
        (f"An incremental pipeline duplicates records on retry. Given these schemas, write an idempotent merge and explain the deduplication key.", ddl),
        (f"Write a type-2 slowly changing dimension update from {src} into {tgt}_history that closes old rows and inserts new versions in one transaction.", ddl + f"\n-- {tgt}_history adds valid_from, valid_to, is_current"),
        (f"Keep only the latest row per {key} from {src}, breaking ties deterministically. Show two approaches and compare cost.", ddl),
        (f"Events arrive up to {n} hours late. Design the incremental query and watermark so late rows are applied exactly once.", ddl),
        (f"Backfill the last {n} days of {tgt} without double counting. Compare partition overwrite and MERGE.", ddl + "\n-- table is partitioned by date(updated_at)"),
        (f"This join inflates revenue. Explain the fan-out and fix the query.\n\nSELECT o.{key}, SUM(o.amount) FROM {src} o JOIN items i ON i.{key} = o.{key} GROUP BY o.{key};", ddl + f"\nCREATE TABLE items ({key} BIGINT, sku TEXT, qty INT);"),
        (f"Produce a running total of amount per {key} ordered by updated_at, and explain frame semantics (ROWS vs RANGE).", ddl),
        (f"Sessionize clickstream rows with a {n * 5}-minute inactivity gap using window functions.", f"CREATE TABLE clicks (user_id BIGINT, ts TIMESTAMP, url TEXT);"),
        (f"Find rows in {src} with no match in {tgt}. Explain why NOT IN can return nothing when NULLs exist and give a safe form.", ddl),
        (f"A CDC feed sends inserts, updates and deletes. Write an idempotent apply step into {tgt} that handles deletes and out-of-order events.", ddl + "\n-- feed adds op CHAR(1) in ('I','U','D') and lsn BIGINT"),
    ]
    q, d = T[i]
    return f"{q}\n\n```sql\n{d}\n```"


# ---------------------------------------------------------------- summarization
SERV = ["payments API", "login service", "search index", "order queue", "image CDN", "billing cron", "metrics pipeline", "mobile gateway"]
CAUSES = [("an expired TLS certificate", "renewed the certificate and added a 30-day expiry alert"),
          ("a schema migration that locked a hot table", "moved the migration to an online tool and added a lock-timeout guard"),
          ("a bad config push that halved connection pool size", "rolled back the config and added canary validation"),
          ("a memory leak in a new release", "reverted the release and opened a leak investigation"),
          ("a misconfigured autoscaler cooldown", "tuned the cooldown and added a scale-out load test"),
          ("a third-party DNS outage", "added a secondary resolver and a failover runbook"),
          ("a full disk caused by unrotated logs", "enabled rotation and added disk-usage alerts at 80%"),
          ("a retry storm after a short network blip", "added jittered backoff and a retry budget"),
          ("an unindexed query introduced by a feature flag", "added the index and a slow-query gate in review"),
          ("a stuck leader election in the metadata store", "restarted the quorum and documented the recovery steps")]


def summ(i, v, rng):
    s, (cause, fix) = _pick(rng, SERV), CAUSES[i]
    h, m = rng.randint(0, 22), rng.randint(0, 5) * 10
    t = lambda off: f"{(h + (m + off) // 60) % 24:02d}:{(m + off) % 60:02d}"
    pct, users, mins = rng.randint(12, 90), rng.randint(300, 90000), rng.randint(25, 140)
    report = (f"Incident report INC-{rng.randint(1000, 9999)} ({s}).\n"
              f"{t(0)} Monitoring shows error rate on the {s} rising to {pct}%.\n"
              f"{t(7)} On-call acknowledges the page and opens a bridge; roughly {users} users see failures.\n"
              f"{t(19)} Team checks recent deploys and dashboards; first hypothesis is capacity, which is ruled out.\n"
              f"{t(mins // 2)} Engineers find signs of {cause}.\n"
              f"{t(mins)} Service recovers after mitigation; error rate returns below 0.5%.\n"
              f"Follow-up: the team {fix}. Customer support sent a status update at {t(mins + 15)}. "
              f"An open question is why the staging environment did not show the problem.")
    ask = ["Given this incident report, summarize the timeline, suspected cause, and next actions.",
           "Summarize this incident for an executive audience: timeline, cause, customer impact, next actions.",
           "Write a blameless post-incident summary with timeline, root cause, and action items."][v % 3 if v else 0]
    if i != 0 or v:
        ask = ["Given this incident report, summarize the timeline, suspected cause, and next actions.",
               "Summarize this incident for an executive audience: timeline, cause, customer impact, next actions.",
               "Write a blameless post-incident summary with timeline, root cause, and action items."][(i + v) % 3]
    return f"{ask}\n\n{report}"


# -------------------------------------------------------------------- reasoning
def reason(i, v, rng):
    a, b, c = rng.randint(4, 9), rng.randint(10, 25), rng.randint(2, 6)
    names = rng.sample(["Ana", "Ben", "Chen", "Dara", "Eli", "Fay", "Gus", "Hana"], 5)
    T = [
        (f"Given these delivery constraints and capacities, build a schedule and explain the trade-offs.\n\nTrucks: T1 carries {b} pallets, T2 carries {b + 4}, T3 carries {b - 3}. Orders: A {a} pallets due 10:00, B {a + 5} due 12:00, C {a + 2} due 12:00, D {a + 8} due 15:00. Each trip takes 2 hours round trip; depot opens 08:00; one dock loads one truck at a time (30 min)."),
        (f"Schedule four {c * 15}-minute meetings among {names[0]}, {names[1]}, {names[2]} and {names[3]} between 09:00 and 12:00. {names[0]} is out 10:00-10:45, {names[1]} must finish by 11:30, {names[2]} needs a break after any back-to-back pair. Give a valid plan and justify it."),
        (f"You have a budget of {b * 100} dollars for three projects with costs {b * 40}, {b * 35}, {b * 50} and benefits 9, 7, 12. Which combination maximizes benefit, and what would change if the budget were {b * 120}?"),
        (f"Build a weekly roster for {names[0]}, {names[1]}, {names[2]}, {names[3]}, {names[4]}: each shift needs 2 people, nobody works more than {c + 2} shifts, and {names[4]} cannot work weekends. 14 shifts total. Show the roster and check the constraints."),
        (f"A train leaves at 09:{b:02d} at {b + 60} km/h; a second leaves the same station {a * 5} minutes later at {b + 90} km/h on the same line. When does the second catch up and how far from the station? Show the reasoning."),
        (f"A bag has {a} red, {a + 2} blue and {c} green marbles. Draw 3 without replacement. What is the probability of exactly two of one color? Walk through the calculation."),
        (f"Five people ({', '.join(names)}) sit in a row. {names[0]} is not next to {names[1]}; {names[2]} is somewhere left of {names[3]}; {names[4]} is at an end. List all valid orders or explain how to count them."),
        (f"Allocate {b * 10} engineer-days across three teams whose marginal value drops after {b * 3}, {b * 4} and {b * 2} days. Propose an allocation and justify it with the trade-offs."),
        (f"A service stores {a * 100} GB now and grows {c + 3}% per month; storage costs ${a}/GB-month and a migration costs ${b * 100}. When does migrating to a cheaper tier at ${a / 2:.1f}/GB-month pay off?"),
        (f"Schedule a round-robin among {names[0]}, {names[1]}, {names[2]}, {names[3]} so everyone plays everyone once with at most {c % 3 + 1} games per round. Give the schedule and explain why it is fair."),
    ]
    return T[i]


GEN = {"kubernetes": k8s, "python": py, "sql": sql, "summarization": summ, "reasoning": reason}


def build(seed=20261213):
    prompts = []
    for ci, cat in enumerate(CATEGORIES):
        seen = set()
        for i in range(10):
            for v in range(3):
                rng = random.Random(f"{seed}/{cat}/{i}/{v}")
                text = GEN[cat](i, v, rng)
                if text in seen:  # reseed until distinct (keeps >=25 distinct per category)
                    for k in range(1, 50):
                        text = GEN[cat](i, v, random.Random(f"{seed}/{cat}/{i}/{v}/{k}"))
                        if text not in seen:
                            break
                seen.add(text)
                prompts.append({"id": f"{cat}-{i:02d}-{v}", "category": cat, "text": text})
    digest = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()[:16]
    return {"seed": seed, "sha256_16": digest, "categories": CATEGORIES, "labels": LABELS, "prompts": prompts}


if __name__ == "__main__":
    c = build()
    by = {k: sum(1 for p in c["prompts"] if p["category"] == k) for k in CATEGORIES}
    distinct = {k: len({p["text"] for p in c["prompts"] if p["category"] == k}) for k in CATEGORIES}
    print(c["sha256_16"], by, distinct)
