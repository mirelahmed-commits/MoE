#!/bin/bash
# usage: MOE_LAB_BUCKET=<bucket> ops/watch_run.sh WORKER_ID DRIVER_ID   - prints one line whenever something changes: instance states, S3 run objects, newest bench.log lines.
# Looks at EC2 and S3 FIRST (they work when the driver is unreachable), then the driver over SSM. Exits when both instances are gone.
cd "$(dirname "$0")/.."; export PATH="$PWD/.tools/bin:$PATH"; W=$1; D=$2; B=${MOE_LAB_BUCKET:?set MOE_LAB_BUCKET (see config.env.example)}; REGION=${AWS_REGION:-us-east-1}; RUN_PREFIX=${RUN_PREFIX:-bench-}; last=""
while true; do
  st=$(aws ec2 describe-instances --region $REGION --instance-ids $W $D --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text 2>&1 | awk '{print substr($1,1,12)"="$2}' | tr '\n' ' ')
  run=$(aws s3 ls s3://$B/results/ 2>/dev/null | grep -E "^$RUN_PREFIX" | awk '{print $2}' | tail -1 | tr -d '/')
  nobj=$([ -n "$run" ] && aws s3 ls s3://$B/results/$run/ --recursive 2>/dev/null | wc -l | tr -d ' ')
  logl=$([ -n "$run" ] && aws s3 cp s3://$B/results/$run/_run/bench.log - 2>/dev/null | grep -E "ARM |tune:|FATAL|UNEXPECTED|gate:|stage .* done|FINALIZE|sustained:|S3 verification|poweroff|waiting for the worker" | tail -2 | cut -c1-230)
  cur="$(date -u +%H:%M) EC2[$st] run=$run objs=$nobj
$logl"
  core="EC2[$st] run=$run objs=$nobj $logl"
  [ "$core" != "$last" ] && { echo "$cur"; last="$core"; }
  echo "$st" | grep -qE "terminated" && [ "$(echo "$st" | grep -o terminated | wc -l)" -ge 2 ] && { echo "BOTH TERMINATED"; break; }
  sleep 120
done
