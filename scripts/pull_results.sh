#!/bin/bash
# Copy EVERYTHING the experiments wrote to S3 results/ onto this Mac. Run it before `terraform destroy` (the instances'
# disks are deleted with them; S3 results/ survives destroy, but pull a local copy anyway).
#   scripts/pull_results.sh --profile default --bucket <BUCKET> [--dest ./results]
set -euo pipefail
PROFILE=default; BUCKET=""; DEST=./results; RUN=""
while [ $# -gt 0 ]; do case "$1" in --profile) PROFILE="$2"; shift 2;; --bucket) BUCKET="$2"; shift 2;; --dest) DEST="$2"; shift 2;; --run) RUN="$2"; shift 2;; *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$BUCKET" ] || { echo "need --bucket"; exit 2; }
mkdir -p "$DEST"
if [ -n "$RUN" ]; then SRC="s3://$BUCKET/results/$RUN/"; DEST="$DEST/$RUN"; else SRC="s3://$BUCKET/results/"; fi   # --run ID pulls one benchmark run
mkdir -p "$DEST"
aws s3 sync "$SRC" "$DEST/" --profile "$PROFILE" --only-show-errors
echo "pulled to $DEST:"; find "$DEST" -maxdepth 2 -mindepth 1 -type d | sort | head -40
echo "objects: $(find "$DEST" -type f | wc -l | tr -d ' ')   size: $(du -sh "$DEST" | cut -f1)"
