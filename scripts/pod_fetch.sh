#!/usr/bin/env bash
# Copy run records, judging sheets, and logs from a GPU pod back to this Mac, and check
# the copies. Run it before stopping the pod: a pod without a volume loses its files.
# Usage: scripts/pod_fetch.sh HOST PORT
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1 port=$2
pod() {
  ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
    -i ~/.ssh/id_ed25519 -p "$port" "root@$host" "$@"
}
stamp=$(date +%Y%m%d-%H%M)
landing="artifacts/models/pod-$stamp"
mkdir -p "$landing"
pod "cd /workspace/project && tar czf - artifacts/runs logs \$(ls -d artifacts/judging 2>/dev/null)" \
  | tar xzf - -C "$landing"
# Run records and judging sheets are kept in git; never overwrite one already here.
mkdir -p artifacts/runs artifacts/judging
cp -n "$landing"/artifacts/runs/*.json artifacts/runs/ 2>/dev/null || true
cp -n "$landing"/artifacts/judging/* artifacts/judging/ 2>/dev/null || true

expected=$(pod "cd /workspace/project && find artifacts/runs artifacts/judging -type f 2>/dev/null \
  | sort | xargs sha256sum" | awk '{print $1}')
copied=$(cd "$landing" && find artifacts/runs artifacts/judging -type f 2>/dev/null \
  | sort | xargs shasum -a 256 | awk '{print $1}')
if [ "$expected" = "$copied" ]; then
  echo "All $(echo "$copied" | wc -l | tr -d ' ') files match the pod. Logs are in $landing."
else
  echo "MISMATCH: copies differ from the pod. Don't stop the pod; run this again." >&2
  exit 1
fi
