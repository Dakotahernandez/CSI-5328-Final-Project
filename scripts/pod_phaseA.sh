#!/usr/bin/env bash
# Phase A (2026-12-04): retrieval and answer fixes on top of the "focused2" prompt.
# Create the pod with the "ai-slides-results" network volume attached when possible:
# each arm is saved there by scripts/pod_save.sh as soon as it finishes, then copied to the Mac.
#   a gate:    BGE reranker v2-m3 drops passages below a threshold tuned on dev
#   b check:   self-check pass (generation.verify)
#   c both:    gate + self-check
#   d rerank:  retrieve 20, rerank, keep the best 10 (no threshold)
# Dev (55) and in-domain (16) first, then held-out (66) for every arm; the held-out
# answers are graded only for the arm chosen on dev, written down before grading.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=NO
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')" \
  > logs/reranker_download.log 2>&1 || echo "reranker download failed"
export HF_HUB_OFFLINE=1
U=".venv/bin/unnamed -e config/experiments/corpus2026.yaml"
BASE="--set generation.backend=transformers --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn --set eval.generation_sample=1000 --set generation.prompt=focused2"
V4="--set generation.adapter=artifacts/models/generator_v4"
RR="--set retrieval.rerank_model=BAAI/bge-reranker-v2-m3"
DEV="--split dev --questions data/eval/questions_iter_dev.jsonl"
IND="--split test --questions data/eval/questions_indomain.jsonl"
HELD="--split test --questions data/eval/questions_iter_heldout.jsonl"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label" || echo "FAILED $label"; bash scripts/pod_save.sh; }

# Gate threshold from dev only: the highest threshold that still keeps a passage from a
# relevant case for at least 85% as many answerable dev questions as no threshold does.
.venv/bin/python scripts/tune_gate.py -e config/experiments/corpus2026.yaml \
  --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn \
  > logs/gate_tuning.log 2>&1
T=$(.venv/bin/python - <<'PY'
import json
t = json.load(open("artifacts/gate_tuning.json"))["table"]
best = t[0]["answerable_keep_gold"]
ok = [r["threshold"] for r in t if r["answerable_keep_gold"] >= 0.85 * best]
print(max(ok) if ok else 0.0)
PY
)
echo "gate threshold $T" | tee logs/gate_choice.log
GATE="$RR --set retrieval.rerank_min_score=$T"
CHECK="--set generation.verify=true"
WIDE="$RR --set retrieval.rerank_min_score=0.0 --set retrieval.top_k=20 --set retrieval.rerank_keep=10"

for model in v4 base; do
  M=""; [ $model = v4 ] && M="$V4"
  for set in dev indomain; do
    Q=$DEV; [ $set = indomain ] && Q=$IND
    run $set-$model-gate $M $GATE eval generation $Q
    run $set-$model-check $M $CHECK eval generation $Q
    run $set-$model-both $M $GATE $CHECK eval generation $Q
    run $set-$model-rerank $M $WIDE eval generation $Q
  done
done
touch logs/DEV_DONE
for model in v4 base; do
  M=""; [ $model = v4 ] && M="$V4"
  run heldout-$model-gate $M $GATE eval generation $HELD
  run heldout-$model-check $M $CHECK eval generation $HELD
  run heldout-$model-both $M $GATE $CHECK eval generation $HELD
  run heldout-$model-rerank $M $WIDE eval generation $HELD
done
touch logs/RUNS_DONE
echo "PHASE A DONE $(date -u)"
# Backstop: stop this pod from inside if its own environment provides runpodctl
# credentials. Nothing here reads or prints a key; it does nothing when they're absent.
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "pod-side stop failed (Mac-side stop is primary)"
fi
