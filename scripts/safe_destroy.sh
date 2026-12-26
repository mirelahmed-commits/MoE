#!/bin/bash
# Refuses to print the destroy command until results are safe: S3 results/ must hold worker evidence, and a local copy
# must exist. It destroys NOTHING itself.
#   scripts/safe_destroy.sh --profile default --bucket BUCKET --local ./results
set -euo pipefail
PROFILE=default; BUCKET=""; LOCAL=./results
while [ $# -gt 0 ]; do case "$1" in --profile) PROFILE="$2"; shift 2;; --bucket) BUCKET="$2"; shift 2;; --local) LOCAL="$2"; shift 2;; *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$BUCKET" ] || { echo "need --bucket"; exit 2; }
N_S3=$(aws s3 ls "s3://$BUCKET/results/" --recursive --profile "$PROFILE" | wc -l | tr -d ' ')
N_W=$(aws s3 ls "s3://$BUCKET/results/" --recursive --profile "$PROFILE" | grep -c '/worker/' || true)
N_L=$(find "$LOCAL" -type f 2>/dev/null | wc -l | tr -d ' ')
echo "S3 results objects: $N_S3 (worker evidence: $N_W)    local copy files: $N_L"
if [ "$N_W" -eq 0 ]; then echo "NOT SAFE: no worker evidence in S3. On the worker run: sudo /opt/lab/export_evidence.sh FINAL"; exit 1; fi
if [ "$N_L" -eq 0 ]; then echo "NOT SAFE: no local copy. Run scripts/pull_results.sh first."; exit 1; fi
echo "SAFE. Instances' disks will be lost; S3 shards + results survive (bucket has force_destroy=false). Teardown:"
echo "  cd terraform/qwen4-moe && terraform destroy -var enable_worker=true -var enable_driver=<true|false> -var lab_bundle_sha256=\$(cat ../../build/lab_bundle.sha256)"
echo "  (or, to keep the bucket and drop only the compute:  terraform apply -var enable_worker=false -var enable_driver=false)"
