#!/bin/bash
# STAGING: export the instrumented layer's experts from the pinned checkpoint, verify, upload shards + lab bundle.
# Uses YOUR staging AWS profile (needs s3:PutObject on the bucket). The worker never uses it: the worker's role can
# only READ experts/ and lab/ (bucket policy). Run this after the bucket exists and BEFORE the worker is launched,
# so the worker's 3-hour clock is not spent on staging.
#
#   scripts/stage.sh --profile default --bucket <BUCKET> [--layers 0] [--python PY]
#   scripts/stage.sh --local ./stage_out [--experts 0-7]        # dry run on this Mac, no AWS at all
#   scripts/stage.sh --profile default --bucket B --bundle-only  # rebuild + upload ONLY the lab bundle (shards already staged and verified)
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE=""; BUCKET=""; LAYERS="0"; PY=python3; LOCAL=""; EXPERTS=""; BUNDLE_ONLY=0
while [ $# -gt 0 ]; do case "$1" in
  --profile) PROFILE="$2"; shift 2;; --bucket) BUCKET="$2"; shift 2;; --layers|--layer) LAYERS="$2"; shift 2;;
  --python) PY="$2"; shift 2;; --bundle-only) BUNDLE_ONLY=1; shift;; --local) LOCAL="$2"; shift 2;; --experts) EXPERTS="$2"; shift 2;;
  *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$LOCAL" ] || { [ -n "$BUCKET" ] && [ -n "$PROFILE" ] || { echo "need --profile and --bucket (or --local DIR)"; exit 2; }; }
$PY -c "import torch, safetensors, boto3" 2>/dev/null || { echo "missing deps: $PY -m pip install -r expertcache/requirements.txt"; exit 1; }
EXP=(); [ -n "$EXPERTS" ] && EXP=(--experts "$EXPERTS")
if [ -n "$LOCAL" ]; then DEST=(--out "$LOCAL"); else DEST=(--bucket "$BUCKET" --profile "$PROFILE"); fi

for LAYER in $( [ "$BUNDLE_ONLY" = 1 ] && echo "" || echo "$LAYERS" | tr ',' ' '); do
  echo "== 1/4 export layer $LAYER from the pinned checkpoint (range reads, no full download)"
  $PY -m expertcache.shards export --layer "$LAYER" "${DEST[@]}" ${EXP[@]+"${EXP[@]}"}
  echo "== 2/4 verify layer $LAYER: re-read every object and check sha256 + shapes against the manifest"
  $PY -m expertcache.shards verify --layer "$LAYER" "${DEST[@]}"
done
echo "== 3/4 build the lab bundle"
./scripts/build_bundle.sh build
SHA=$(cat build/lab_bundle.sha256)
if [ -n "$LOCAL" ]; then
  mkdir -p "$LOCAL/lab"; cp build/lab_bundle.tgz build/lab_bundle.sha256 "$LOCAL/lab/"
  echo "== 4/4 (local dry run) bundle copied to $LOCAL/lab/ ; nothing was uploaded"
else
  echo "== 4/4 upload bundle (s3://$BUCKET/lab/)"
  aws s3 cp build/lab_bundle.tgz "s3://$BUCKET/lab/lab_bundle.tgz" --profile "$PROFILE" --only-show-errors
  aws s3 cp build/lab_bundle.sha256 "s3://$BUCKET/lab/lab_bundle.sha256" --profile "$PROFILE" --only-show-errors
fi
echo
echo "staged. Launch the worker with:"
echo "  terraform apply -var enable_worker=true -var lab_bundle_sha256=$SHA"
