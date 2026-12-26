"""DEV ONLY. Fake OpenAI-compatible server for testing the dashboard plumbing without the GPU box.
Not Qwen4. Router traces from here are tagged source="mock". Env: MOCK_NO_TRACE=1 -> no trace route,
MOCK_FAIL_RATE=0.2 -> 20% of requests fail with HTTP 500.
"""
import asyncio, json, os, random, time
from aiohttp import web

STEPS, SEQ = [], [0]
MET = {"requests": 0}
NO_TRACE = os.environ.get("MOCK_NO_TRACE") == "1"
FAIL = float(os.environ.get("MOCK_FAIL_RATE", "0"))


async def healthz(_): return web.Response(text="mock ok")
async def models(_): return web.json_response({"data": [{"id": "mock-qwen4"}]})


async def chat(req):
    b = await req.json()
    if random.random() < FAIL:
        return web.json_response({"error": "mock failure"}, status=500)
    text = b["messages"][-1]["content"]
    n_in = int(len(text.split()) * 1.4) + 8
    n_out = min(b.get("max_tokens", 64), 40)
    if not b.get("stream", False):                      # JMeter path: one JSON body with usage
        await asyncio.sleep(0.05 + 0.002 * n_out)
        MET["requests"] += 1
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": "mock " * n_out}}],
                                  "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}})
    rng = random.Random(text[:40])
    def step(n):
        SEQ[0] += 1
        STEPS.append({"seq": SEQ[0], "ts": time.time(), "n": n, "ids": [rng.sample(range(60), 4) for _ in range(min(n, 4096))]})
    step(n_in)
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await r.prepare(req)
    await asyncio.sleep(0.15)
    for i in range(n_out):
        step(1)
        c = {"choices": [{"delta": {"content": f"tok{i} "}}]}
        await r.write(f"data: {json.dumps(c)}\n\n".encode()); await asyncio.sleep(0.02)
    u = {"choices": [], "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}}
    await r.write(f"data: {json.dumps(u)}\n\n".encode()); await r.write(b"data: [DONE]\n\n")
    return r


async def trace(req):
    since = int(req.query.get("since", "0"))
    head = SEQ[0]
    steps = [] if since < 0 else [s for s in STEPS if s["seq"] > since]
    return web.json_response({"source": "mock", "layer": 0, "head": head, "steps": steps})


async def metrics(_):
    return web.json_response({"source": "MOCK (not Qwen4)", "timing": {"steps": MET["requests"]},
                              "cache": {"mode": "mock", "gpu_hits": 0, "gpu_misses": 0, "s3_gets": 0}})


app = web.Application()
app.add_routes([web.get("/healthz", healthz), web.get("/v1/models", models), web.post("/v1/chat/completions", chat), web.get("/lab/metrics", metrics)])
if not NO_TRACE:
    app.add_routes([web.get("/lab/router_trace", trace)])
web.run_app(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8080")))
