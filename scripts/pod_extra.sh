#!/usr/bin/env bash
# Extra test questions (2026-11-30): 50 answerable and 14 unanswerable questions in
# data/eval/questions_extra.jsonl, each drafted from a randomly sampled passage rather
# than from retriever results. Same settings as the earlier answer experiments.
# Usage on a prepared pod: POD=A bash scripts/pod_extra.sh   (or POD=B)
#   A: base Gemma with the first MiniLM, BM25 and the final BGE retriever; also base
#      Gemma with BGE on the original 34 test questions (never run before).
#   B: v3 and v4 with the first MiniLM; v4 with BGE on the extra and original questions.
# Writes one blind judging sheet per pod.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
POD=${POD:?set POD=A or POD=B}
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
GEN="--set generation.backend=transformers"
MINILM="--set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever"
BGE="--set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn"
BM25="--set retrieval.mode=bm25"
V3="--set generation.adapter=artifacts/models/generator_v3"
V4="--set generation.adapter=artifacts/models/generator_v4"
Q=data/eval/questions_extra.jsonl
STARTED=$(mktemp)

$U eval check-questions --questions "$Q"

run() {
  local label=$1 arms=$2 settings=$3
  shift 3
  $U $GEN $settings eval generation "$@" --arms "$arms" --label "$label"
}

if [ "$POD" = A ]; then
  run extra-base-trained rag,full "$MINILM" --split test --questions "$Q"
  run extra-base-bm25 full "$BM25" --split test --questions "$Q"
  run extra-base-bge full "$BGE" --split test --questions "$Q"
  run base-bge full "$BGE" --split test
else
  run extra-v3-trained full "$MINILM $V3" --split test --questions "$Q"
  run extra-v4-trained rag,full "$MINILM $V4" --split test --questions "$Q"
  run extra-v4-bge full "$BGE $V4" --split test --questions "$Q"
  run v4-bge full "$BGE $V4" --split test
fi

runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort)
$U eval judging-sheet $runs --out "artifacts/judging/extra-$POD-$(date +%Y%m%d-%H%M).csv"
echo "EXTRA $POD DONE"
