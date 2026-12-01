#!/usr/bin/env bash
# Improvement iterations on the 2026 corpus (2026-12-01). Dev questions only until the
# final held-out run. Usage on a prepared pod: STAGE=iter1 bash scripts/pod_iter.sh
#   iter1:   base and v4 with the old and the "focused" prompt on dev, plus the
#            in-domain refusal check with the focused prompt.
#   heldout: BEST="--set ..." settings of the best fix, and v4, on the held-out set.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# The pod's IP is shared and Hugging Face rate-limits it; the model is already
# downloaded, so stay offline and skip the optional hub kernels (as in the c2026-v4 run).
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
STAGE=${STAGE:?set STAGE}
U=".venv/bin/unnamed -e config/experiments/corpus2026.yaml"
BASE="--set generation.backend=transformers --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn --set eval.generation_sample=1000"
V4="--set generation.adapter=artifacts/models/generator_v4"
FOCUSED="--set generation.prompt=focused"
DEV="--split dev --questions data/eval/questions_iter_dev.jsonl"
HELD="--split test --questions data/eval/questions_iter_heldout.jsonl"
IND="--split test --questions data/eval/questions_indomain.jsonl"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label"; }

if [ "$STAGE" = iter1 ]; then
  run dev-base-old eval generation $DEV
  run dev-v4-old $V4 eval generation $DEV
  run dev-base-focused $FOCUSED eval generation $DEV
  run dev-v4-focused $V4 $FOCUSED eval generation $DEV
  run indomain-base-focused $FOCUSED eval generation $IND
  run indomain-v4-focused $V4 $FOCUSED eval generation $IND
elif [ "$STAGE" = heldout ]; then
  run heldout-v4 $V4 eval generation $HELD
  run heldout-best ${BEST:?set BEST} eval generation $HELD
fi
echo "STAGE $STAGE DONE"
