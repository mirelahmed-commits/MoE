# Runbook: CPU driver is the primary experiment runner

Historical layer-0 flow (see docs/REPRODUCE.md for the all-layer pilots). Mac = Terraform, shard staging, manual control (SSM sessions). Driver (t3.large, same subnet)
= JMeter + orchestrator + prompt corpus, talking to the worker on its PRIVATE IP. Worker = vLLM + plugin.

```
Mac ──SSM──► driver  (/opt/lab/run_experiments.sh, JMeter, corpus)  ──private IP :8080──► worker lab proxy ─► vLLM (127.0.0.1:8000)
Mac ──SSM──► worker  (/opt/lab/start_vllm.sh, verify_offload.py, nvidia-smi)
driver ─HTTPS─► S3 results/<label>/driver/ , results/_driver-auto/        worker ─HTTPS─► S3 results/<label>/worker/ (+ gpu.csv)
```
Network: worker SG ingress = TCP 8080 from the driver SG only; driver SG has no ingress; driver egress = 443 anywhere + 8080 to the
worker SG. No public inference endpoint exists. Both instances have a public IPv4 only for outbound SSM/S3/image traffic.
Lifetime: worker poweroff at 180 min after its boot; driver at 176 (it boots after the worker); both terminate on shutdown.

## A. Mac (once)
```zsh
cd <repo root>
python3 -m venv .venv-lab && source .venv-lab/bin/activate && pip install -r expertcache/requirements.txt
brew install --cask session-manager-plugin          # for aws ssm start-session
```
The Mac does NOT need Docker or JMeter any more.

## B. Stage (Mac; 4 resources, no instances)
```zsh
cd terraform/qwen4-moe && terraform init
terraform plan -out=stage.tfplan          # expect: 4 to add (bucket, policy, public-access-block, worker SG)
terraform apply stage.tfplan && cd ../..
source local/env.sh; B=$MOE_LAB_BUCKET
scripts/stage.sh --profile $AWS_PROFILE --bucket $B --layers 0 --python python3    # exports, verifies, uploads; prints bundle sha256
```

## C. Launch both instances (3-hour clock starts at apply)
```zsh
cd terraform/qwen4-moe
terraform plan -var enable_worker=true -var lab_bundle_sha256=$(cat ../../build/lab_bundle.sha256) -out=run.tfplan
#   expect: 6 to add (worker, driver, driver SG, 3 SG rules) once stage.tfplan is applied; check worst_case_cost_usd and that there is no budget warning
terraform apply run.tfplan
WID=$(terraform output -raw worker_instance_id); DID=$(terraform output -raw driver_instance_id); terraform output; cd ../..
```

## D. Check private connectivity (Mac -> driver shell)
```zsh
aws ssm start-session --target $DID
sudo cat /var/log/lab-status                 # "jmeter image built", "prompt corpus check ok"
sudo /opt/lab/check_worker.sh                # 503 = worker proxy reachable over the private IP, vLLM still loading; 200 = ready
sudo tail -3 /var/log/lab-worker-probe.log   # one line every 30 s
```
`000` or a timeout = security group / worker not up. Do not start experiments until it prints 200.

## E. Experiments (each is two shells: worker mode switch, driver run)
Worker shell (`aws ssm start-session --target $WID`), driver shell as above. Order: resident reference, then cached, then s3direct.
```zsh
# 1 reference
[worker] sudo /opt/lab/start_vllm.sh resident-eager         # wait for check_worker.sh = 200 on the driver
[driver] sudo /opt/lab/run_experiments.sh resident-eager MP --requests 24
[worker] sudo /opt/lab/export_evidence.sh resident-eager
# 2 cached: GO / NO-GO first
[worker] sudo /opt/lab/start_vllm.sh cached && sudo python3 /opt/lab/plugin/ops/verify_offload.py cached    # NO-GO -> sudo poweroff
[driver] sudo /opt/lab/run_experiments.sh cached-cal CAL --cal-n 40 --concurrency 4
[driver] sudo /opt/lab/run_experiments.sh cached-w   WE  --chain-n 100 --requests 30 --concurrency 4        # your 6-phase chain + mixed
[driver] sudo /opt/lab/run_experiments.sh cached-f   F   --calibration /opt/lab/results/cached-cal/calibration.json --requests 30
[driver] sudo /opt/lab/run_experiments.sh cached-m   MP  --requests 24
[driver] sudo /opt/lab/run_experiments.sh cached-t   T
[worker] sudo /opt/lab/export_evidence.sh cached
# 3 s3direct (last; drop it first if time is short)
[worker] sudo /opt/lab/start_vllm.sh s3direct && sudo python3 /opt/lab/plugin/ops/verify_offload.py s3direct
[driver] sudo /opt/lab/run_experiments.sh s3direct MP --requests 12
[worker] sudo /opt/lab/export_evidence.sh s3direct
```
Runs are DETACHED: `tail -f /opt/lab/results/LABEL/run.log`, `systemctl status lab-run-LABEL`, abort with `sudo systemctl stop lab-run-LABEL`.
Running a call twice with the same label appends to the same folder; use a new label. Do not run two runs at once.

## F. Watch the GPU (worker shell)
```zsh
watch -n1 nvidia-smi ; tail -f /opt/lab/trace/gpu.csv ; sudo docker logs -f qwen4 | grep lab-expertcache
curl -s localhost:8080/lab/metrics | jq '.activity, .layers'
```
Stop (sudo poweroff on the worker) on any FATAL / parity-failed line or if apply_offloaded stays 0.

## G. Results and teardown (Mac) - BEFORE destroy
```zsh
scripts/pull_results.sh --profile $AWS_PROFILE --bucket $B --dest ./results-s3
python3 analysis/analyze.py results-s3/cached-w/driver --worker results-s3/cached/worker
scripts/safe_destroy.sh --profile $AWS_PROFILE --bucket $B --local ./results-s3     # prints the destroy command only when results are safe
cd terraform/qwen4-moe && terraform apply -var enable_worker=false                # drops both instances, keeps the bucket
```
What lands in S3: driver `results/<label>/driver/` (JMeter .jtl + logs per phase, stream/parity files, worker_gpu.csv, metrics snapshots
that include nvidia-smi, run.log), `results/_driver-auto/` every 10 min, `results/_driver-final/` at T+164 min; worker
`results/<label>/worker/` (vllm.log, trace/ gpu.csv at 1 Hz, cache_events, requests, phases, nvidia-smi -q), every 20 min and at T+168.
