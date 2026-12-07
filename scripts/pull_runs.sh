#!/bin/bash
# Mac-side copy loop for a pod run (2026-12-04 rule: copy each arm back as it finishes).
# Usage: nohup scripts/pull_runs.sh HOST PORT DEST_DIR DATE_PREFIX LOGNAME > DEST_DIR/pull.log 2>&1 &
#   e.g. scripts/pull_runs.sh 1.2.3.4 22016 artifacts/models/pod-phaseA 20261204T phaseA.log
# Every minute: copies run records named DATE_PREFIX* not yet here, and the run log.
# Ends once the pod's logs/RUNS_DONE exists and everything is copied, or after 6 hours.
set -u
host=$1 port=$2 dest=$3 prefix=$4 logname=$5
mkdir -p "$dest/runs" "$dest/logs"
SSH="ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -i $HOME/.ssh/id_ed25519 -p $port root@$host"
for i in $(seq 1 360); do
  files=$($SSH "cd /workspace/project && ls artifacts/runs/ | grep -E '^($prefix|generator_v[0-9]+_adapter)'; test -f logs/RUNS_DONE && echo RUNS_DONE" 2>/dev/null)
  for f in $files; do
    [ "$f" = RUNS_DONE ] && continue
    [ -s "$dest/runs/$f" ] || scp -q -o ConnectTimeout=15 -i "$HOME/.ssh/id_ed25519" -P "$port" \
      "root@$host:/workspace/project/artifacts/runs/$f" "$dest/runs/$f"
  done
  scp -q -o ConnectTimeout=15 -i "$HOME/.ssh/id_ed25519" -P "$port" \
    "root@$host:/workspace/project/logs/$logname" "$dest/logs/$logname" 2>/dev/null
  echo "$(date '+%H:%M:%S') $(ls "$dest/runs" | wc -l | tr -d ' ') runs on Mac"
  case "$files" in *RUNS_DONE*) echo ALL_COPIED; exit 0;; esac
  sleep 60
done
