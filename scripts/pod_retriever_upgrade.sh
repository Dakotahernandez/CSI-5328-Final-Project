#!/usr/bin/env bash
# Train two retriever candidates with hard negatives, then score every retriever on the
# dev split, alone and fused with BM25. The winner is the candidate with the highest
# dev Recall@10, a rule fixed before any results; only it is then scored on test,
# separately, so the test split is used once. About 1-1.5 hours on an A40.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
U=".venv/bin/unnamed"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Close-but-wrong passages, mined with the current trained MiniLM.
$U train mine-negatives
# Both candidates share the GPU; each fits easily in 46 GB.
$U -e config/experiments/retriever_minilm_hn.yaml train retriever > logs/retriever_minilm_hn.log 2>&1 &
MINILM=$!
$U -e config/experiments/retriever_bge_hn.yaml train retriever > logs/retriever_bge_hn.log 2>&1 &
BGE=$!
wait $MINILM
wait $BGE

$U eval retrieval --split dev --hybrid \
  --model artifacts/models/retriever \
  --model artifacts/models/retriever_minilm_hn \
  --model artifacts/models/retriever_bge_hn
echo "UPGRADE DEV DONE"
