#!/usr/bin/env bash
# Held-out rerun (2026-12-04): the default prompt and the dev winner (focused2), v4 first,
# then base; then "focused" for both (not graded). Same settings as iterations 1 and 2. Each finished arm is copied back
# from the Mac as soon as its run record appears.
set -uo pipefail
# Create the pod with the "ai-slides-results" network volume attached: each arm is saved
# there by scripts/pod_save.sh as soon as it finishes, then copied to the Mac.
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
U=".venv/bin/unnamed -e config/experiments/corpus2026.yaml"
BASE="--set generation.backend=transformers --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn --set eval.generation_sample=1000"
V4="--set generation.adapter=artifacts/models/generator_v4"
HELD="--split test --questions data/eval/questions_iter_heldout.jsonl"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label" || echo "FAILED $label"; bash scripts/pod_save.sh; }
run heldout-v4-default $V4 --set generation.prompt=default eval generation $HELD
run heldout-v4-focused2 $V4 --set generation.prompt=focused2 eval generation $HELD
run heldout-base-default --set generation.prompt=default eval generation $HELD
run heldout-base-focused2 --set generation.prompt=focused2 eval generation $HELD
run heldout-v4-focused $V4 --set generation.prompt=focused eval generation $HELD
run heldout-base-focused --set generation.prompt=focused eval generation $HELD
touch logs/RUNS_DONE
echo "HELDOUT DONE $(date -u)"
# Backstop: stop this pod from inside if the pod's own environment provides runpodctl
# credentials. Nothing here reads or prints a key; it does nothing when they're absent.
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "pod-side stop failed (Mac-side stop is primary)"
fi
