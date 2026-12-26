# Runbook: business benchmark (unattended, driver-run)

Question: does the VRAM that one S3-backed Qwen4 MoE layer frees (measured 238 MiB on the L40S) let the server carry more output
tokens/s inside the same latency targets, and does it lower cost per million output tokens?

**Status: historical layer-0 runbook** (one offloaded layer; the other 39 stay resident). It was executed once; its results are summarized in the README. For the all-layer pilots use `docs/REPRODUCE.md`.

## What the run does (one command on the driver)
`sudo /opt/lab/bench_run.sh` starts `jmeter/bench.py` as a detached unit. Same GPU, one vLLM server at a time, driven from the CPU driver over
the worker's private IP (admin endpoints are enabled only because the driver exists; the worker security group admits port 8080 from the
driver's security group only).

| order | arm | server settings | workload | answers |
|---|---|---|---|---|
| gate | boot server (cached) | GO/NO-GO (`verify_offload.py`) then 6-request smoke test | - | fail cheaply before spending the window |
| A1 | `A_cached_matched` | KV 10 GiB fixed, seqs 16, 64 slots, 192 MiB host, layer 0 | parity set (conc 1) + conc 1/4/8 via JMeter and streaming probe | comparison 1 |
| A2 | `A_resident_matched` | same KV, seqs, generation settings | same | comparison 1 |
| C1 | `C_resident_kvbound` | KV 1.5 GiB fixed, seqs 64 | ladder 4,8,16,24,32; every prompt a distinct ~2,000-token request | comparison 2 (KV binds) |
| C2 | `C_cached_kvbound` | KV = 1.5 GiB + the VRAM A measured cached mode saves (fallback 238 MiB), i.e. equal total VRAM | same | comparison 2 (KV binds) |
| B1 | `B_cached_util` | `--gpu-memory-utilization 0.92`, vLLM sizes KV, seqs 64 | ladder 4,8,16,32,64; corpus prompts (short) | comparison 2 (natural headroom) |
| B2 | `B_resident_util` | same | same | comparison 2 (natural headroom) |

Why two capacity pairs: the corpus prompts are only 32 to 138 tokens, so at concurrency 64 they need about 13k KV tokens of the ~294k
available. KV capacity never binds there, so extra KV cannot raise throughput. The C pair forces a KV-bound regime (long-context prompts,
small KV) and gives cached mode exactly the VRAM it saved. If C shows no gain, the 238 MiB is not worth throughput at this scale.

Per arm: restart (or adopt a server that already has the settings) -> wait ready -> GO gate (offload modes) -> smoke -> stages -> export worker
evidence -> sync driver results to S3. Groups A, C, B are all-or-nothing: a group that cannot finish before the deadline is skipped whole.

## Safety
* Deadline counts from DRIVER boot: `bench_deadline_minutes` (default 160), minus a 10-minute export reserve. Driver cutoff is 176 min, worker 180 min (Terraform backstop).
* Per-stage timeouts kill the stage's process group and its JMeter containers.
* Any failure (not ready, NO-GO, smoke failed, stage crash/timeout, SIGTERM, unexpected exception) -> logs + worker evidence exported, S3 sync, **both instances stop**. A wrapper runs the same finalize if the Python process itself dies.
* `sudo touch /opt/lab/KEEP_ALIVE` keeps instances up for debugging (expiry timers still terminate them). Abort: `sudo systemctl stop lab-bench`.
* Unique results prefix per run: `s3://<bucket>/results/bench-<UTC>-<hex>/` (earlier runs are never overwritten).

## Results layout
```
results/<run id>/_run/{bench.log,bench_summary.json,plan.json,stdout.log}
results/<run id>/<arm id>/driver/{arm.json,vram.csv,status_at_ready.json,metrics_*.json,verify.txt,smoke.jsonl,<stage>/...}
results/<run id>/<arm id>/worker/{vllm.log,trace/,nvidia-smi.txt,...}
results/<run id>/_final/worker/        results/<run id>/driver_all/   (whole driver tree, last sync)
```

## Commands, in order (each step creates cost or writes to S3; read the plan first)
```zsh
cd <repo root>               # needs the AWS CLI and session-manager-plugin on PATH
source local/env.sh         # your copy of config.env.example; defines MOE_LAB_BUCKET, AWS_PROFILE, AWS_REGION
B=$MOE_LAB_BUCKET

# 1. [S3 WRITE] upload the new bundle only (shards are already staged and verified). The build is reproducible: sha must equal build/lab_bundle.sha256
scripts/stage.sh --profile $AWS_PROFILE --bucket $B --bundle-only --python .venv-lab/bin/python

# 2. [CREATES INSTANCES, starts the clock] plan, read it (6 to add; check the worst-case cost and any budget warning it prints), apply
cd terraform/qwen4-moe
terraform plan -var enable_worker=true -var lab_bundle_sha256=$(cat ../../build/lab_bundle.sha256) -out=bench.tfplan
terraform apply bench.tfplan
DID=$(terraform output -raw driver_instance_id); WID=$(terraform output -raw worker_instance_id); cd ../..
#    fully hands-off alternative: add  -var bench_autorun=true  to the plan; the driver then starts step 4 by itself

# 3. open the driver shell (about 10 min after apply: the driver builds the JMeter image first) and look at the plan
aws ssm start-session --target $DID
sudo cat /var/log/lab-status                      # needs: "jmeter image built", "prompt corpus check ok"
sudo /opt/lab/bench_run.sh --plan-only            # prints arms, timeouts, and whether it fits the deadline

# 4. THE unattended command (detached; safe to close the shell)
sudo /opt/lab/bench_run.sh                        # prints the run id and the S3 prefix
#    optional flags, e.g.:  --deadline-min 120   --ladder-short 4,8,16,32   --slo-ttft-s 3 --slo-e2e-s 12   --layers 0

# 5. follow (driver shell)
tail -f /opt/lab/results/bench-*/_run/bench.log
# follow the GPU (second shell:  aws ssm start-session --target $WID)
watch -n1 nvidia-smi ; curl -s localhost:8080/lab/metrics | jq '.activity, .layers."0".cache.by_origin' ; curl -s localhost:8080/lab/admin/status | jq .config
sudo docker logs -f qwen4 2>&1 | grep -E "lab-expertcache|KV cache size|FATAL"

# 6. after it finishes (both instances stop themselves), on the Mac
scripts/pull_results.sh --profile $AWS_PROFILE --bucket $B --run <run id> --dest ./results-s3
.venv-lab/bin/python analysis/bench_report.py results-s3/<run id>            # writes _report/BENCH_REPORT.md
cd terraform/qwen4-moe && terraform plan -var enable_worker=false -out=down.tfplan && terraform apply down.tfplan   # removes the (already terminated) compute from state
```
Latency targets are inputs to `bench_report.py` (`--slo-ttft/--slo-e2e/--slo-ttft-long/--slo-e2e-long`), recomputed from per-request records, so they can
be changed after the run. Defaults (3 s / 12 s short, 10 s / 25 s long-context) are placeholders chosen from the previous run's numbers: confirm them.

## Needs runtime changes or new staging (flagged, not done)
* **More offloaded layers**: `--layers 0,1,2,...` needs those layers' shards in S3 first (`stage.sh --layers`, an S3 write plus ~2 min and 432 MiB per layer) and a bundle rebuild. Slots and host RAM are per layer.
* **Larger KV**: no code change (`KV_MIB` / `KV=util` overrides in `start_vllm.sh`), but the plugin's prefill/decode classification uses `LAB_MAX_NUM_SEQS`; it follows the override, and is exact only at concurrency 1.
* **`max_model_len` > 8192** is overridable (`MAX_LEN`) but not exercised.
* MIG: out of scope.
