# Reproducing the all-layer experiments

This guide launches paid AWS resources. Read every `terraform plan` before applying. Nothing in the repo contains account values: you
supply them through `terraform/qwen4-moe/terraform.tfvars` and `local/env.sh`, both git-ignored copies of the `*.example` files.

## 0. What you need
- An AWS account and CLI profile, a region where you can launch `g6e.2xlarge` (one L40S). Capacity varies by zone: if a pinned subnet is
  refused, set `-var worker_placement=ec2` and let EC2 choose; the driver is then placed in the worker's actual subnet.
- An existing VPC and subnet with outbound internet (SSM, S3 and image pulls), two AMIs (Deep Learning Base OSS Nvidia Driver GPU,
  Ubuntu 22.04; Amazon Linux 2023), and an existing EC2 instance profile whose role has `AmazonSSMManagedInstanceCore` plus
  `iam/worker-role-policy.example.json` (rendered with your bucket name).
- Terraform ≥ 1.5, Python 3 with `pip install -r expertcache/requirements.txt`, the AWS CLI and `session-manager-plugin`.
- Hugging Face access to the pinned checkpoint named in `terraform/qwen4-moe/variables.tf` (`model_repo`, `model_revision`).
  Check that checkpoint's license before use. The repo does not redistribute weights.

## 1. Configure (one place, two files)
```bash
cp config.env.example local/env.sh                                   # edit: MOE_LAB_BUCKET, AWS_PROFILE, AWS_REGION
cp terraform/qwen4-moe/terraform.tfvars.example terraform/qwen4-moe/terraform.tfvars   # edit all <placeholders>
source local/env.sh
python3 scripts/check_release.py --config      # offline: examples, variables and scripts agree
scripts/render_iam.sh iam/worker-role-policy.example.json > local/worker-role-policy.json   # attach to your worker role yourself
scripts/render_iam.sh iam/moe-lab-ssm-session.example.json > local/ssm-session-policy.json  # for the human operator
```
`shard_bucket_name` (tfvars) and `MOE_LAB_BUCKET` (env) must be the same string; `region`/`AWS_REGION` and `aws_profile`/`AWS_PROFILE` likewise.
The check script verifies the tfvars example lists exactly the variables Terraform requires and that every script variable is documented.

## 2. Create the bucket (no instances)
```bash
cd terraform/qwen4-moe && terraform init
terraform plan -out=stage.tfplan     # expect 4 resources: bucket, bucket policy, public-access block, worker security group
terraform apply stage.tfplan && cd ../..
```

## 3. Export, verify and upload the 40-layer shard set (10,240 shards, about 16.9 GiB)
```bash
# download the pinned checkpoint files (3 safetensors + index) into build/ckpt, then:
python -m expertcache.coverage enumerate --ckpt build/ckpt --out build/coverage.json
python -m expertcache.coverage export    --ckpt build/ckpt --out build/shards_all
python -m expertcache.coverage verify    --out build/shards_all
python -m expertcache.coverage sizes     --out build/shards_all
aws s3 sync build/shards_all/experts "s3://$MOE_LAB_BUCKET/experts" --profile "$AWS_PROFILE" --only-show-errors
scripts/stage.sh --profile "$AWS_PROFILE" --bucket "$MOE_LAB_BUCKET" --bundle-only      # builds and uploads the lab bundle; prints its sha256
```
The export is reproducible: the global manifest contains no timestamps, so two exports of the same checkpoint revision give the same
`manifest_all.json` hash. For the measured runs it was `8e44d319a7d3c8f7a270371a65606cb2c1341de3749c5c9a91dffe7d577d3c0c`.
The lab bundle tarball hash is reproducible when built by `scripts/stage.sh` (it builds in `build/`); building in another directory gives the same file contents but a different tarball hash.
Do not overwrite shards that already exist in the bucket without comparing size and checksum first.

## 4. Launch a pilot (starts the cost clock; plan first, read it, then apply)
Slot-budget pilot (authoritative host store; arms: resident reference, 224 and 192 slots), about 60 minutes of a 120-minute cap:
```bash
cd terraform/qwen4-moe
SHA=$(cat ../../build/lab_bundle.sha256)
terraform plan -out=pilot.tfplan -var enable_worker=true -var worker_placement=ec2 -var lab_bundle_sha256=$SHA \
  -var offload_layers=0-39 -var host_policy=authoritative -var host_mib=18000 \
  -var kv_cache_gib=16 -var max_model_len=36864 -var max_num_seqs=128 \
  -var expiry_minutes=120 -var bench_deadline_minutes=108 -var bench_export_reserve_minutes=10 \
  -var budget_usd=<your ceiling> -var bench_autorun=true -var "bench_extra_args=--plan allayer-slots"
terraform apply pilot.tfplan
```
The driver starts `jmeter/bench.py` by itself, exports evidence to `s3://$MOE_LAB_BUCKET/results/<run id>/` and both instances terminate
at the cap. The first all-layer pilot used `bench_extra_args="--plan allayer-pilot"`, `host_policy=victim` and `host_mib=13600`.
Use `ops/watch_run.sh WORKER_ID DRIVER_ID` (needs `MOE_LAB_BUCKET`) to follow it. The layer-0 flow is in `docs/RUNBOOK_BENCH.md` and `docs/RUNBOOK_DRIVER.md`.

## 4b. VRAM-to-compute pilot (does saved VRAM become qualifying traffic?)
Same stack, a long-context workload, and arms on one GPU: a tight resident budget, offload at the same KV, offload with the measured saved VRAM reinvested as KV, and a large-KV resident reference. One L40S (`g6e.2xlarge`) is enough.
```bash
cd terraform/qwen4-moe
SHA=$(cat ../../build/lab_bundle.sha256)
terraform plan -out=vram.tfplan -var enable_worker=true -var worker_placement=ec2 -var lab_bundle_sha256=$SHA \
  -var host_policy=authoritative -var host_mib=18000 -var max_model_len=36864 -var max_num_seqs=128 -var kv_cache_gib=16 \
  -var expiry_minutes=150 -var bench_deadline_minutes=140 -var bench_export_reserve_minutes=10 -var bench_autorun=true \
  -var budget_usd=<your ceiling> -var budget_target_usd=<your ceiling> \
  -var "bench_extra_args=--plan vram --vr-slots 224 --vr-arms R_tight,O224_fixed,O224_use,R_big --vr-use-ungated 1 --vr-force 1 --sl-kv-margin-mib 256"
terraform apply vram.tfplan
```
- **Always pass `-var host_policy=authoritative`.** The Terraform default is the older write-back policy; an offload arm on it measures the wrong design. The pilot now refuses to run an offload arm unless the server reports the authoritative policy.
- `--vr-use-ungated 1` runs the reinvestment arm even if fixed-KV offload missed the latency targets. Without it that arm is skipped.
- The pilot first proves the workload is memory-bound (a tight KV allocation fails where a large one qualifies), then sizes the reinvestment arm as the tight KV plus the measured reclaimed VRAM minus the margin.
- Report: `python3 analysis/vram_report.py results-s3/<run id>` (comparison, per-rung table, qualifying tokens/s, cost per million tokens, and a fleet projection kept separate from the measurements).
- The MIG packing pilot (`--plan mig`) needs a single-H100 instance (`p5.4xlarge`); it has been tested only against a fake worker.

## 5. Collect, report, tear down
```bash
scripts/pull_results.sh --profile "$AWS_PROFILE" --bucket "$MOE_LAB_BUCKET" --run <run id> --dest ./results-s3
python3 analysis/slots_report.py results-s3/<run id>        # writes results-s3/<run id>/_report/SLOTS_REPORT.md
scripts/safe_destroy.sh --profile "$AWS_PROFILE" --bucket "$MOE_LAB_BUCKET" --local ./results-s3
cd terraform/qwen4-moe && terraform apply -var enable_worker=false       # keeps the bucket and shards
```
`results-s3/` is git-ignored: raw logs and per-request records stay local. Publish only curated summaries under `results-public/`.

## 6. Offline checks (no AWS, no GPU)
```bash
python3 scripts/check_release.py            # config consistency, syntax, terraform validate, and a secret/account scan of the files git would publish
python3 -m expertcache.test_cache           # needs torch (CPU is fine); the CUDA stream/event path is only exercised on a GPU
```
