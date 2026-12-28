#!/bin/bash
# Build the lab bundle that the worker and the optional driver pull from S3.
#   bundle/expertcache/*.py           vLLM plugin + cache + store + shard code (tests excluded)
#   bundle/lab_expertcache-0.1.dist-info/   entry point so vLLM finds the plugin (group vllm.general_plugins)
#   bundle/Dockerfile.offload         pinned image + boto3
#   bundle/ops/                       verify_offload.py (GO / NO-GO check run on the worker)
#   bundle/analysis/                  analyze.py, parity.py
#   bundle/jmeter/                    JMeter image, plan, seeded prompts, workload builder, orchestrator, streaming probe
# Prints the sha256 that must be passed to Terraform (-var lab_bundle_sha256=...).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-build}; rm -rf "$OUT/bundle" "$OUT/lab_bundle.tgz" "$OUT/lab_bundle.sha256"; mkdir -p "$OUT/bundle/expertcache" "$OUT/bundle/lab_expertcache-0.1.dist-info" "$OUT/bundle/jmeter" "$OUT/bundle/ops" "$OUT/bundle/analysis"
for f in __init__ cache store shards offload_plugin; do cp expertcache/$f.py "$OUT/bundle/expertcache/"; done
cp expertcache/Dockerfile.offload "$OUT/bundle/"
cat > "$OUT/bundle/lab_expertcache-0.1.dist-info/METADATA" <<'M'
Metadata-Version: 2.1
Name: lab-expertcache
Version: 0.1
M
cat > "$OUT/bundle/lab_expertcache-0.1.dist-info/entry_points.txt" <<'M'
[vllm.general_plugins]
lab_expertcache = expertcache.offload_plugin:register
M
cp -r jmeter/Dockerfile jmeter/run_in_container.sh jmeter/workload.py jmeter/stream_probe.py jmeter/run_experiments.py jmeter/benchlib.py jmeter/bench.py jmeter/allayer_run.py jmeter/allayer_workload.py jmeter/allayer_checks.py jmeter/mig_bench.py jmeter/vram_bench.py jmeter/plan jmeter/data "$OUT/bundle/jmeter/"
cp ops/verify_offload.py ops/lab_admin.py ops/mig_admin.py "$OUT/bundle/ops/"
cp analysis/analyze.py analysis/parity.py analysis/bench_report.py "$OUT/bundle/analysis/"
# reproducible tarball: sorted names, fixed mtime/owner
# bsdtar (macOS) has no --sort: normalise mtimes, feed tar a SORTED file list, and use gzip -n (no timestamp in the header) so two builds
# of the same sources give the same sha256 (a Terraform plan made with that sha stays valid after stage.sh rebuilds the bundle)
find "$OUT/bundle" -exec touch -t 202601010000 {} +
COPYFILE_DISABLE=1 tar --sort=name --mtime='2026-01-01 00:00Z' --owner=0 --group=0 --numeric-owner -cf - -C "$OUT/bundle" . 2>/dev/null | gzip -n -9 > "$OUT/lab_bundle.tgz" \
  || ( cd "$OUT/bundle" && find . | LC_ALL=C sort | COPYFILE_DISABLE=1 tar -cf - -T - --no-recursion 2>/dev/null | gzip -n -9 > "../lab_bundle.tgz" )
SHA=$(shasum -a 256 "$OUT/lab_bundle.tgz" | cut -d' ' -f1)
echo "$SHA" > "$OUT/lab_bundle.sha256"
echo "bundle: $OUT/lab_bundle.tgz ($(du -h "$OUT/lab_bundle.tgz" | cut -f1))"
echo "sha256: $SHA"
