#!/usr/bin/env bash
# The retrieval scaling test (docs/corpus-scaling-plan.md): Recall@10 at 10k, 100k, 1M and
# all of LePaRD's passages, for the trained BGE and the first trained MiniLM.
#
# From the Mac:  scripts/pod_sync.sh HOST PORT scale
# On the pod:    cd /workspace/project && nohup bash scripts/pod_scale.sh > logs/scale.log 2>&1 &
# Then copy back artifacts/runs/*eval-retrieval-scale.json and terminate the pod.
# Rough time on an A40 or A100 (estimate): 10 minutes counting citations, 30-40 encoding.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
.venv/bin/python scripts/retrieval_scale.py \
  --all-data data/raw/lepard/all_data.csv.gz --batch-size 512 --block 200000 "$@"
echo "SCALE DONE"
