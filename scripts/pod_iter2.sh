#!/usr/bin/env bash
# Iteration 2 plus the held-out test, back to back in one pod session (2026-12-03).
#   dev (55) + in-domain (16): base and v4 with "focused2"
#   held-out (66): v4 then base, each with default, focused and focused2
# Same settings as iteration 1. Touches logs/RUNS_DONE at the end, which starts
# selfstop.sh's 20-minute stop timer.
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
DEV="--split dev --questions data/eval/questions_iter_dev.jsonl"
HELD="--split test --questions data/eval/questions_iter_heldout.jsonl"
IND="--split test --questions data/eval/questions_indomain.jsonl"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label" || echo "FAILED $label"; bash scripts/pod_save.sh; }
P() { echo "--set generation.prompt=$1"; }

run dev-base-focused2 $(P focused2) eval generation $DEV
run dev-v4-focused2 $V4 $(P focused2) eval generation $DEV
run indomain-base-focused2 $(P focused2) eval generation $IND
run indomain-v4-focused2 $V4 $(P focused2) eval generation $IND
for p in default focused focused2; do run heldout-v4-$p $V4 $(P $p) eval generation $HELD; done
for p in default focused focused2; do run heldout-base-$p $(P $p) eval generation $HELD; done
touch logs/RUNS_DONE
echo "ITER2 DONE $(date -u)"
