"""MoE Lab load generator + live dashboard (runs in Docker on the Mac).

Talks to the Qwen4 vLLM server through the SSM tunnel (ENDPOINT, default
http://host.docker.internal:8080). The dashboard itself is published on 127.0.0.1 only.
"""
import asyncio
import collections
import json
import os
import random
import statistics
import time
import uuid
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

import corpus as corpus_mod

ENDPOINT = os.environ.get("ENDPOINT", "http://host.docker.internal:8080").rstrip("/")
DATA = Path(os.environ.get("DATA_DIR", "/data"))
CORPUS_SEED = int(os.environ.get("CORPUS_SEED", "20261213"))
PORT = int(os.environ.get("PORT", "8090"))
# Fixed generation settings: identical for every request, every mode, every run.
GEN = {"max_tokens": 256, "temperature": 0.0, "seed": 1234, "stream": True,
       "stream_options": {"include_usage": True}}
MAX_CONC = 8

CORPUS = corpus_mod.build(CORPUS_SEED)
BY_CAT = {c: [p for p in CORPUS["prompts"] if p["category"] == c] for c in CORPUS["categories"]}


def now():
    return time.time()


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def build_sequence(cats, mode):
    """Same seeded per-category order in both modes; only the interleaving differs."""
    order = {}
    for c in cats:
        ps = list(BY_CAT[c])
        random.Random(f"{CORPUS_SEED}/order/{c}").shuffle(ps)
        order[c] = ps
    if mode == "grouped":
        return [p for c in cats for p in order[c]]
    seq = []
    for k in range(max(len(v) for v in order.values())):
        for c in cats:
            if k < len(order[c]):
                seq.append(order[c][k])
    return seq


class Tracer:
    """Reads router traces from the server's /lab/router_trace. Unavailable until real traces exist."""

    def __init__(self):
        self.available = False
        self.source = None
        self.layer = None
        self.note = "not probed yet"

    async def get(self, session, since):
        try:
            async with session.get(f"{ENDPOINT}/lab/router_trace", params={"since": since},
                                   timeout=ClientTimeout(total=10)) as r:
                if r.status != 200:
                    self.available, self.note = False, f"server returned HTTP {r.status} (no router tracer running)"
                    return None
                j = await r.json()
                self.available = True
                self.source, self.layer, self.note = j.get("source"), j.get("layer"), "ok"
                return j
        except Exception as e:
            self.available, self.note = False, f"{type(e).__name__}: {e}"
            return None


TRACER = Tracer()


class Run:
    def __init__(self, cfg):
        self.id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self.cfg = cfg
        self.dir = DATA / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seq = build_sequence(cfg["categories"], cfg["mode"])
        self.cursor = 0
        self.t0 = now()
        self.deadline = self.t0 + cfg["duration_s"]
        self.stop = asyncio.Event()
        self.status = "running"
        self.done = []          # completed request records
        self.active = {}        # id -> record
        self.errors = 0
        self.cancelled = 0
        self.series = collections.deque(maxlen=600)
        self.tasks = []
        self.model = None

    def target_conc(self):
        if not self.cfg["ramp"]:
            return self.cfg["concurrency"]
        third = self.cfg["duration_s"] / 3
        el = now() - self.t0
        return 1 if el < third else 4 if el < 2 * third else 8

    def next_prompt(self):
        p = self.seq[self.cursor % len(self.seq)]
        self.cursor += 1
        return p, self.cursor - 1

    def write(self, name, obj):
        with open(self.dir / name, "a") as f:
            f.write(json.dumps(obj) + "\n")

    def save_meta(self):
        meta = {"id": self.id, "status": self.status, "config": self.cfg, "generation_settings": GEN,
                "endpoint": ENDPOINT, "model": self.model, "corpus_seed": CORPUS_SEED,
                "corpus_sha256_16": CORPUS["sha256_16"], "started": self.t0, "ended": now() if self.status != "running" else None,
                "requests": len(self.done), "errors": self.errors, "cancelled": self.cancelled,
                "sequence_length": len(self.seq), "prompts_sent": self.cursor,
                "router_trace": {"available": TRACER.available, "source": TRACER.source, "layer": TRACER.layer}}
        (self.dir / "run.json").write_text(json.dumps(meta, indent=2))


RUN = None
RECENT_ERRORS = collections.deque(maxlen=30)


async def one_request(run, session, prompt, idx, worker, probe=False):
    rec = {"id": uuid.uuid4().hex[:10], "run": run.id if run else None, "category": prompt["category"],
           "prompt_id": prompt["id"], "prompt_index": idx, "mode": run.cfg["mode"] if run else "probe",
           "worker": worker, "prompt": prompt["text"], "output": "", "status": "running"}
    active = run.active if run else {}
    # Overlap flag: a request is "alone" only if nothing else was in flight at any point of its life.
    rec["overlap"] = bool(active)
    for other in active.values():
        other["overlap"] = True
    active[rec["id"]] = rec

    head = None
    if TRACER.available:
        j = await TRACER.get(session, -1)
        head = j["head"] if j else None
    rec["trace_head_start"] = head

    payload = {"model": run.model if run else probe_model(), "messages": [{"role": "user", "content": prompt["text"]}], **GEN}
    t0 = time.perf_counter()
    rec["start_ts"] = now()
    chunks = 0
    try:
        async with session.post(f"{ENDPOINT}/v1/chat/completions", json=payload) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                j = json.loads(data)
                if j.get("usage"):
                    rec["input_tokens"] = j["usage"].get("prompt_tokens")
                    rec["output_tokens"] = j["usage"].get("completion_tokens")
                d = (j.get("choices") or [{}])[0].get("delta") or {}
                text = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                if text:
                    chunks += 1
                    if "ttft_s" not in rec:
                        rec["ttft_s"] = time.perf_counter() - t0
                    if len(rec["output"]) < 6000:
                        rec["output"] += text
        rec["status"] = "ok"
        if rec.get("output_tokens") is None:
            rec["output_tokens"] = chunks
            rec["output_tokens_note"] = "server sent no usage; counted stream chunks"
    except asyncio.CancelledError:
        rec["status"] = "cancelled"
        raise
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        rec["total_s"] = time.perf_counter() - t0
        rec["end_ts"] = now()
        active.pop(rec["id"], None)
        if rec["status"] == "ok" and rec.get("ttft_s") is not None and rec.get("output_tokens", 0) > 1 and rec["total_s"] > rec["ttft_s"]:
            rec["decode_tok_s"] = (rec["output_tokens"] - 1) / (rec["total_s"] - rec["ttft_s"])
        if rec["status"] == "error":
            RECENT_ERRORS.appendleft({"ts": rec["end_ts"], "id": rec["id"], "category": rec["category"], "error": rec["error"]})
            if run:
                run.errors += 1
        if rec["status"] == "cancelled" and run:
            run.cancelled += 1
        # Router trace attribution: only exact when this request ran completely alone.
        rec["router"] = {"status": "unavailable", "note": TRACER.note}
        if rec["status"] == "ok" and TRACER.available and head is not None:
            if rec["overlap"]:
                rec["router"] = {"status": "not_attributed", "note": "other requests were in flight; vLLM batches their tokens together"}
            else:
                await asyncio.sleep(0.3)
                j = await TRACER.get(session, head)
                steps = (j or {}).get("steps", [])
                if steps:
                    rec["router"] = {"status": "ok", "source": j.get("source"), "layer": j.get("layer"),
                                     "steps": [{"phase": "prefill" if s["n"] > 1 else "decode", "n": s["n"], "ids": s["ids"]} for s in steps]}
                else:
                    rec["router"] = {"status": "unavailable", "note": "tracer reachable but returned no steps for this request"}
        if run:
            run.done.append(rec)
            run.write("requests.jsonl", {k: v for k, v in rec.items() if k != "router"})
            if rec["router"]["status"] == "ok":
                run.write("traces.jsonl", {"request": rec["id"], "category": rec["category"], "router": rec["router"]})
        else:
            PROBES.append(rec)
    return rec


PROBES = collections.deque(maxlen=20)
_MODEL = {"id": None}


def probe_model():
    return _MODEL["id"] or "unknown"


def new_session():
    return ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=None, sock_connect=10, sock_read=180))


async def fetch_model(session):
    async with session.get(f"{ENDPOINT}/v1/models", timeout=ClientTimeout(total=10)) as r:
        r.raise_for_status()
        _MODEL["id"] = (await r.json())["data"][0]["id"]
        return _MODEL["id"]


async def worker(run, session, w):
    while not run.stop.is_set() and now() < run.deadline:
        if w >= run.target_conc():
            await asyncio.sleep(0.2)
            continue
        p, idx = run.next_prompt()
        await one_request(run, session, p, idx, w)


async def sampler(run):
    last = 0
    while run.status == "running":
        await asyncio.sleep(1)
        snap = snapshot(run)
        run.series.append({"t": round(now() - run.t0, 1), "rate": snap["rate"], "active": snap["active"],
                           "ttft_p50": snap["ttft_p50"], "tok_s": snap["tok_s"], "errors": snap["errors"]})
        run.write("series.jsonl", run.series[-1])


async def supervise(run):
    sess = new_session()
    try:
        run.model = await fetch_model(sess)
        run.save_meta()
        n = MAX_CONC if run.cfg["ramp"] else run.cfg["concurrency"]
        run.tasks = [asyncio.create_task(worker(run, sess, w)) for w in range(n)]
        samp = asyncio.create_task(sampler(run))
        waiter = asyncio.create_task(asyncio.wait(run.tasks))
        stopper = asyncio.create_task(run.stop.wait())
        await asyncio.wait({waiter, stopper}, return_when=asyncio.FIRST_COMPLETED)
        if run.stop.is_set():
            for t in run.tasks:
                t.cancel()   # in-flight streams are closed -> vLLM aborts them
        await asyncio.gather(*run.tasks, return_exceptions=True)
        run.status = "stopped" if run.stop.is_set() else "completed"
        samp.cancel()
        stopper.cancel()
    except Exception as e:
        run.status = "failed"
        RECENT_ERRORS.appendleft({"ts": now(), "id": "-", "category": "-", "error": f"run failed to start: {type(e).__name__}: {e}"})
    finally:
        run.save_meta()
        await sess.close()


def snapshot(run):
    if run is None:
        return {"state": "idle"}
    t = now()
    done = run.done
    win = [r for r in done if t - r["end_ts"] <= 10 and r["status"] == "ok"]
    last = [r for r in done[-30:] if r["status"] == "ok" and r.get("ttft_s") is not None]
    ttfts = [r["ttft_s"] for r in last]
    toks = sum(r.get("output_tokens") or 0 for r in win)
    el = max(1e-6, min(10, t - run.t0))
    return {"state": run.status, "run": run.id, "elapsed": t - run.t0, "duration": run.cfg["duration_s"],
            "target_conc": run.target_conc() if run.status == "running" else 0, "active": len(run.active),
            "completed": sum(1 for r in done if r["status"] == "ok"), "errors": run.errors, "cancelled": run.cancelled,
            "rate": len(win) / el, "tok_s": toks / el, "ttft_p50": pct(ttfts, .5), "ttft_p95": pct(ttfts, .95),
            "sent": run.cursor, "seq_len": len(run.seq), "cfg": run.cfg, "model": run.model}


def light(r):
    return {k: r.get(k) for k in ("id", "category", "prompt_id", "status", "input_tokens", "output_tokens", "ttft_s", "total_s",
                                  "decode_tok_s", "overlap", "error", "start_ts", "mode")} | {"router": r.get("router", {}).get("status")}


# ------------------------------------------------------------------- handlers
async def index(_):
    return web.FileResponse(Path(__file__).parent / "static" / "dashboard.html")


async def api_config(_):
    return web.json_response({"endpoint": ENDPOINT, "categories": CORPUS["categories"], "labels": CORPUS["labels"],
                              "counts": {c: len(v) for c, v in BY_CAT.items()}, "generation_settings": GEN,
                              "corpus_seed": CORPUS_SEED, "corpus_sha256_16": CORPUS["sha256_16"], "max_concurrency": MAX_CONC})


async def api_connectivity(_):
    out = {"endpoint": ENDPOINT, "checked_from": "inside this container"}
    async with new_session() as s:
        for name, path in (("health", "/healthz"), ("models", "/v1/models")):
            try:
                async with s.get(ENDPOINT + path, timeout=ClientTimeout(total=8)) as r:
                    out[name] = {"ok": r.status == 200, "status": r.status}
                    if name == "models" and r.status == 200:
                        _MODEL["id"] = (await r.json())["data"][0]["id"]
                        out["model"] = _MODEL["id"]
            except Exception as e:
                out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        await TRACER.get(s, -1)
    out["router_trace"] = {"available": TRACER.available, "source": TRACER.source, "layer": TRACER.layer, "note": TRACER.note}
    out["ok"] = bool(out.get("models", {}).get("ok"))
    return web.json_response(out)


async def api_start(req):
    global RUN
    if RUN and RUN.status == "running":
        return web.json_response({"error": "a run is already active; stop it first"}, status=409)
    b = await req.json()
    cats = [c for c in b.get("categories", []) if c in BY_CAT]
    if not cats:
        return web.json_response({"error": "select at least one category"}, status=400)
    cfg = {"categories": [c for c in CORPUS["categories"] if c in cats], "mode": b.get("mode") if b.get("mode") in ("grouped", "interleaved") else "interleaved",
           "concurrency": int(b.get("concurrency", 1)) if int(b.get("concurrency", 1)) in (1, 4, 8) else 1,
           "ramp": bool(b.get("ramp")), "duration_s": max(10, min(int(float(b.get("duration_min", 5)) * 60), 7200))}
    RUN = Run(cfg)
    RUN.save_meta()
    asyncio.create_task(supervise(RUN))
    return web.json_response({"run": RUN.id, "config": cfg})


async def api_stop(_):
    if RUN and RUN.status == "running":
        RUN.stop.set()
        return web.json_response({"stopping": RUN.id})
    return web.json_response({"stopping": None})


async def api_probe(_):
    """One request through the same code path (used to verify the setup)."""
    async with new_session() as s:
        try:
            await fetch_model(s)
            await TRACER.get(s, -1)
            rec = await one_request(None, s, BY_CAT["kubernetes"][0], 0, "probe", probe=True)
        except Exception as e:
            return web.json_response({"ok": False, "error": f"{type(e).__name__}: {e}"}, status=502)
    return web.json_response({"ok": rec["status"] == "ok", "request": {**light(rec), "output_head": rec["output"][:300], "router": rec["router"]}})


async def api_events(req):
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
    await resp.prepare(req)
    try:
        while True:
            snap = snapshot(RUN)
            snap["series"] = list(RUN.series)[-300:] if RUN else []
            snap["recent_errors"] = list(RECENT_ERRORS)[:10]
            snap["requests"] = [light(r) for r in (RUN.done[-60:][::-1] if RUN else [])]
            snap["router_trace"] = {"available": TRACER.available, "source": TRACER.source, "layer": TRACER.layer, "note": TRACER.note}
            await resp.write(f"data: {json.dumps(snap)}\n\n".encode())
            await asyncio.sleep(1)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return resp


async def api_request(req):
    rid = req.match_info["id"]
    for r in list(RUN.done if RUN else []) + list(PROBES):
        if r["id"] == rid:
            return web.json_response(r)
    return web.json_response({"error": "unknown request"}, status=404)


async def api_router_summary(_):
    by_cat = {}
    n_attr = 0
    for r in (RUN.done if RUN else []):
        ro = r.get("router", {})
        if ro.get("status") != "ok":
            continue
        n_attr += 1
        c = by_cat.setdefault(r["category"], {"prefill": collections.Counter(), "decode": collections.Counter(), "reuse": [], "requests": 0})
        c["requests"] += 1
        prev = None
        for s in ro["steps"]:
            if s["phase"] == "prefill":
                for ids in s["ids"]:
                    c["prefill"].update(ids)
            else:
                ids = s["ids"][0]
                c["decode"].update(ids)
                if prev is not None and ids:
                    c["reuse"].append(len(set(ids) & set(prev)) / len(ids))
                prev = ids
    out = {"available": TRACER.available, "source": TRACER.source, "layer": TRACER.layer, "note": TRACER.note, "attributed_requests": n_attr, "categories": {}}
    for k, c in by_cat.items():
        out["categories"][k] = {"requests": c["requests"], "top_prefill": c["prefill"].most_common(8), "top_decode": c["decode"].most_common(8),
                                "decode_reuse_mean": statistics.mean(c["reuse"]) if c["reuse"] else None, "decode_pairs": len(c["reuse"])}
    return web.json_response(out)


async def api_runs(_):
    runs = []
    for p in sorted((DATA / "runs").glob("*/run.json"), reverse=True)[:30]:
        runs.append(json.loads(p.read_text()))
    return web.json_response(runs)


def make_app():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"corpus-{CORPUS_SEED}.json").write_text(json.dumps(CORPUS, indent=1))
    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/api/config", api_config), web.get("/api/connectivity", api_connectivity),
                    web.post("/api/start", api_start), web.post("/api/stop", api_stop), web.post("/api/probe", api_probe),
                    web.get("/api/events", api_events), web.get("/api/request/{id}", api_request),
                    web.get("/api/router/summary", api_router_summary), web.get("/api/runs", api_runs)])
    return app


if __name__ == "__main__":
    web.run_app(make_app(), host="0.0.0.0", port=PORT, print=lambda *_: print(f"dashboard on :{PORT} -> endpoint {ENDPOINT}", flush=True))
