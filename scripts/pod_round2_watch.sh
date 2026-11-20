#!/usr/bin/env bash
# Run on this Mac while round 2 runs. Two jobs, both ending on their own:
#   relay: when the teacher pod has written B's training file, copy it to pod A.
#   fetch: when a pod prints ROUND2 DONE, copy its results here and check them
#          (scripts/pod_fetch.sh); the pod can then be deleted.
# Usage:
#   scripts/pod_round2_watch.sh relay TEACHER_HOST TEACHER_PORT A_HOST A_PORT
#   scripts/pod_round2_watch.sh fetch HOST PORT
set -euo pipefail
cd "$(dirname "$0")/.."
HARD=data/processed/generator/train-distilled-hard-5000.jsonl
ssh_pod() {
  local host=$1 port=$2
  shift 2
  ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
    -i ~/.ssh/id_ed25519 -p "$port" "root@$host" "$@"
}

case $1 in
  relay)
    th=$2 tp=$3 ah=$4 ap=$5
    # The file is written once, at the end of distillation; wait until it stops growing.
    until ssh_pod "$th" "$tp" "test -f /workspace/project/$HARD" 2>/dev/null; do sleep 60; done
    sleep 20
    ssh_pod "$th" "$tp" "cd /workspace/project && tar czf - $HARD" \
      | ssh_pod "$ah" "$ap" "tar xzf - -C /workspace/project"
    ssh_pod "$ah" "$ap" "wc -l /workspace/project/$HARD"
    echo "RELAYED"
    ;;
  fetch)
    host=$2 port=$3
    until ssh_pod "$host" "$port" "grep -q 'ROUND2 DONE' /workspace/project/logs/round2.log" \
      2>/dev/null; do sleep 60; done
    scripts/pod_fetch.sh "$host" "$port"
    echo "FETCHED $host:$port"
    ;;
  *)
    echo "usage: $0 relay TH TP AH AP | fetch HOST PORT" >&2
    exit 2
    ;;
esac
