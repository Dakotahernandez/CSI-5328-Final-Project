#!/usr/bin/env bash
# Run every experiment for the report on a GPU pod, then build one blind judging sheet.
# Needs the split question set and the trained models in artifacts/models/ (see
# scripts/pod_sync.sh). Takes about an hour on an A40.
# To try it on other questions first: QUESTIONS=path SPLIT=dev bash scripts/pod_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
GEN="--set generation.backend=transformers"
BM25="--set retrieval.mode=bm25"
TRAINED="--set retrieval.mode=dense"
V1="--set generation.adapter=artifacts/models/generator_v1"
V2="--set generation.adapter=artifacts/models/generator_v2"
STARTED=$(mktemp)
SPLIT=${SPLIT:-test}
Q=${QUESTIONS:+--questions $QUESTIONS}

$U eval check-questions $Q
# The retriever's held-out test split, scored once for the report.
$U eval retrieval --split test

run() {
  local label=$1 arms=$2
  shift 2
  $U $GEN "$@" eval generation $Q --split "$SPLIT" --arms "$arms" --label "$label"
}
run base-bm25 alone,rag,full $BM25
run base-trained rag,full $TRAINED
run v1-trained rag,full $TRAINED $V1
run v2-trained rag,full $TRAINED $V2
run v2-bm25 full $BM25 $V2

runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort)
$U eval judging-sheet $runs --out "artifacts/judging/sheet-$(date +%Y%m%d-%H%M).csv"
echo "EXPERIMENTS DONE"
