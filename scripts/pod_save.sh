#!/usr/bin/env bash
# Save run records and logs to the network volume after each arm (2026-12-04 rule:
# results must never live only on a pod's own disk, which a stop or terminate wipes).
# Future pods must be created with the "ai-slides-results" network volume attached
# (Runpod mounts it at /runpod-volume, or at /workspace when chosen as the volume path).
# Usage, from the project folder on a pod: bash scripts/pod_save.sh
set -uo pipefail
cd "$(dirname "$0")/.."
dest=""
for d in /runpod-volume /workspace; do
  # A network volume is its own mount; the pod's ordinary disk is not.
  if mountpoint -q "$d" 2>/dev/null; then dest="$d/ai-slides-results"; break; fi
done
if [ -z "$dest" ]; then
  echo "pod_save: no network volume mounted; results are only on this pod's disk" >&2
  exit 0
fi
mkdir -p "$dest/runs" "$dest/logs"
cp -n artifacts/runs/*.json "$dest/runs/" 2>/dev/null || true
cp logs/*.log "$dest/logs/" 2>/dev/null || true
echo "pod_save: copied to $dest"
