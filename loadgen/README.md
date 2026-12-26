# MoE Lab load generator + dashboard

Runs on your Mac in Docker. Talks to the Qwen4 vLLM server on the AWS worker through your SSM tunnel.
Nothing about the AWS endpoint is made public.

## 1. Tunnel (terminal A, leave running)
Needs the Session Manager plugin (`brew install --cask session-manager-plugin`) and a running worker.
```zsh
aws ssm start-session --target <INSTANCE_ID> --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8080"],"localPortNumber":["8080"]}'
```
(8080 on the worker is the lab proxy: prompt page, `/v1/...` pass-through to vLLM, `/lab/router_trace`.)
Open http://localhost:8080 for the simple prompt box; open the logs in terminal B (below).

## 2. Build + run the dashboard (terminal C)
```zsh
cd moe-lab/loadgen
docker build -t moelab-loadgen .
docker run --rm --name moelab-loadgen -p 127.0.0.1:8090:8090 \
  -v moelab-runs:/data -e ENDPOINT=http://host.docker.internal:8080 moelab-loadgen
```
Dashboard: http://localhost:8090 (published on loopback only). The badge at the top is a connectivity
check made from inside the container.
Raw files live in the `moelab-runs` volume. Copy them out any time (even while it runs):
```zsh
docker cp moelab-loadgen:/data/runs ./runs
```
(Or bind-mount `-v "$PWD/runs:/data"` if Docker Desktop has access to ~/Documents.)

## 3. Live server logs beside it (terminal B)
```zsh
aws ssm start-session --target <INSTANCE_ID>
sudo docker logs -f qwen4        # inside the session: vLLM startup, kernels, each request
sudo journalctl -u lab-proxy -f  # the prompt text the proxy forwarded
```

## 4. Router traces (opt-in, draft)
Normal start keeps CUDA graphs (valid for latency baselines) and emits NO traces, so the router panel
says "unavailable". To collect traces for one layer, on the worker:
```zsh
sudo /opt/lab/start_vllm.sh trace    # forces --enforce-eager: slower, NOT a baseline
sudo /opt/lab/start_vllm.sh          # back to normal
```
Run at concurrency 1: only requests that ran completely alone can be attributed.

## Files
- `corpus.py` seeded corpus: 5 categories x 30 distinct prompts (seed 20261213, hash shown in the dashboard)
- `app.py` load generator + API, `static/dashboard.html` the page
- `tools/mock_vllm.py` DEV ONLY fake server used to test the plumbing; never part of a real run
- Per run: `run.json`, `requests.jsonl`, `traces.jsonl`, `series.jsonl`
