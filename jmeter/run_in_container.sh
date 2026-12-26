#!/bin/sh
# Runs ONE phase in non-GUI mode. Every knob is an env var so `docker run -e ...` stays readable.
# The phase's prompt file is copied to /jmeter/data/phase.tsv (docker cp) by tools/run_experiments.py.
set -eu
OUT=${OUT:-/results}; mkdir -p "$OUT"
exec jmeter -n -t /jmeter/plan/qwen4_chat.jmx \
  -l "$OUT/run.jtl" -j "$OUT/jmeter.log" \
  -Jhost="${HOST:-host.docker.internal}" -Jport="${PORT:-8080}" \
  -Jthreads="${THREADS:-1}" -Jramp_s="${RAMP_S:-0}" -Jduration_s="${DURATION_S:-1800}" \
  -Jmax_tokens="${MAX_TOKENS:-256}" -Jtemperature="${TEMPERATURE:-0}" -Jseed="${GEN_SEED:-1234}" -Jthink_ms="${THINK_MS:-0}" -Jrecycle="${RECYCLE:-false}" -Jstop_eof="${STOP_EOF:-true}" \
  -Jprompt_file="${PROMPT_FILE:-/jmeter/data/phase.tsv}" -Jout_dir="$OUT" -Jrun_label="${RUN_LABEL:-run}" \
  -Jsample_variables=seq,prompt_id,domain,split,length_class,phase,in_tokens,out_tokens,run_label \
  -Jjmeter.save.saveservice.output_format=csv -Jjmeter.save.saveservice.response_data=false \
  -Jjmeter.save.saveservice.latency=true -Jjmeter.save.saveservice.connect_time=true \
  -Jjmeter.save.saveservice.assertion_results_failure_message=true
