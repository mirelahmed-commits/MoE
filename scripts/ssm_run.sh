#!/bin/bash
# usage: scripts/ssm_run.sh INSTANCE_ID 'shell command'   - runs one command in an SSM Session Manager shell, prints its output.
# Uses the same permission as an interactive `aws ssm start-session` (no SendCommand needed).
set -u
ID="$1"; CMD="$2"; M="__END_$$_$RANDOM"
export PATH="$(cd "$(dirname "$0")/.." && pwd)/.tools/bin:$PATH"
{ sleep 4; printf 'export PS1=; stty -echo 2>/dev/null; %s\necho %s$?\nsleep 1\nexit\n' "$CMD" "$M"; sleep ${WAIT:-3}; } \
 | aws ssm start-session --target "$ID" --region us-east-1 2>&1 | tr -d '\r' | sed -e "/^Starting session/d" -e "/^Exiting session/d" -e "/^Cannot perform start session/d" | awk -v m="$M" '{ if (match($0, m "[0-9]+")) { print "EXIT=" substr($0, RSTART+length(m), RLENGTH-length(m)); exit } else if (index($0, "stty -echo") == 0 && index($0, "echo " m) == 0) print }'
