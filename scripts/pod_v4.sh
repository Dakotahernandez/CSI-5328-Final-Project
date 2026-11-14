#!/usr/bin/env bash
# v4 of the answer model: train Gemma on base Gemma's own answers, kept only when their
# sources support them (unnamed/train/distill.py), then test it everywhere v3 was tested.
# Needs the pod set up with: scripts/pod_sync.sh HOST PORT generator
#
# The plan is fixed here, before any v4 result (docs/training-log.md, "v4 plan"):
# one recipe, one training run, no setting chosen on the test questions.
#
# 1. Base Gemma answers the first LIMIT training prompts; the filters pick the targets.
# 2. Train the LoRA adapter on them, with the same settings as v3.
# 3. Dev questions: base Gemma and v4, first MiniLM retriever.
# 4. Test questions: v4 with the first MiniLM retriever and with BM25, as v3 was run.
# 5. Hard tests: v4 on the near-miss and in-domain questions.
# 6. One blind judging sheet of every answer shown.
# About two hours on a 48 GB card. Writes logs/v4.log.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
V4="--set train.generator.targets=distilled --set train.generator.output=artifacts/models/generator_v4"
GEN="--set generation.backend=transformers"
MINILM="--set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever"
BM25="--set retrieval.mode=bm25"
ADAPTER="--set generation.adapter=artifacts/models/generator_v4"
INDOMAIN=data/eval/questions_indomain.jsonl
STARTED=$(mktemp)

# 1. Skipped if the training file is already there.
[ -f data/processed/generator/train-distilled.jsonl ] || \
  $U $GEN $V4 --set generation.max_new_tokens=512 train distill-answers \
    --limit "${LIMIT:-3000}" --batch-size "${BATCH:-16}"

# 2. Skipped if v4 is already trained. A crash, such as running out of GPU memory,
# resumes from the latest checkpoint.
if [ ! -f artifacts/models/generator_v4/adapter_config.json ]; then
  for try in 1 2 3; do $U $V4 train generator && break; echo "RETRY $try"; sleep 15; done
fi
[ -f artifacts/models/generator_v4/adapter_config.json ] || { echo "v4 did not train" >&2; exit 1; }

# Settings go before the command, and the command's own options after it.
run() {
  local label=$1 arms=$2 settings=$3
  shift 3
  $U $GEN $settings eval generation "$@" --arms "$arms" --label "$label"
}
# 3.
run dev-base-trained rag,full "$MINILM" --split dev
run dev-v4-trained rag,full "$MINILM $ADAPTER" --split dev
# 4.
run v4-trained rag,full "$MINILM $ADAPTER" --split test
run v4-bm25 full "$BM25 $ADAPTER" --split test
# 5.
run nearmiss-v4-trained rag,full "$MINILM $ADAPTER" --split test --sources near-miss
run indomain-v4-trained rag,full "$MINILM $ADAPTER" --split test --questions "$INDOMAIN"

# 6.
runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort)
$U eval judging-sheet $runs --out "artifacts/judging/v4-$(date +%Y%m%d-%H%M).csv"
echo "V4 DONE"
