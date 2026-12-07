#!/usr/bin/env bash
# Phase B (2026-12-05): v5 of the answer model. Same recipe as v4 (base Gemma's own answers,
# kept only when their sources support them), with two changes fixed before any v5 result:
#   - the targets are written with the "focused2" prompt, and v5 is trained and run with it;
#   - 10 sources per training prompt, as at answering time (v4 trained on 5).
# Training questions only; never dev or held-out. Then v5 on dev + in-domain, then held-out.
# Needs: scripts/pod_prepare.sh generator, and data/processed/generator/questions-train.jsonl.
# Create the pod with the "ai-slides-results" network volume attached when possible:
# each step is saved there by scripts/pod_save.sh, then copied to the Mac.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
T=".venv/bin/unnamed -e config/experiments/a40.yaml"
V5T="--set generation.backend=transformers --set train.generator.targets=distilled --set train.generator.prompt=focused2 --set train.generator.sources=10 --set train.generator.max_length=4096 --set train.generator.examples=data/processed/generator/train-distilled-v5.jsonl --set train.generator.output=artifacts/models/generator_v5"
# Old replies were written with the default prompt; never reuse them.
[ -f data/processed/generator/distill-replies.jsonl ] && mv data/processed/generator/distill-replies.jsonl data/processed/generator/distill-replies-v4.jsonl
[ -f data/processed/generator/train-distilled-v5.jsonl ] || \
  $T $V5T --set generation.max_new_tokens=512 train distill-answers --limit "${LIMIT:-3000}" --batch-size "${BATCH:-16}" --out train-distilled-v5.jsonl
bash scripts/pod_save.sh
if [ ! -f artifacts/models/generator_v5/adapter_config.json ]; then
  for try in 1 2 3; do $T $V5T train generator && break; echo "RETRY $try"; sleep 15; done
fi
[ -f artifacts/models/generator_v5/adapter_config.json ] || { echo "v5 did not train" >&2; touch logs/RUNS_DONE; exit 1; }
tar czf artifacts/runs/generator_v5_adapter.tgz --exclude checkpoints artifacts/models/generator_v5
bash scripts/pod_save.sh

U=".venv/bin/unnamed -e config/experiments/corpus2026.yaml"
BASE="--set generation.backend=transformers --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn --set eval.generation_sample=1000 --set generation.prompt=focused2 --set generation.adapter=artifacts/models/generator_v5"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label" || echo "FAILED $label"; bash scripts/pod_save.sh; }
run dev-v5-focused2 eval generation --split dev --questions data/eval/questions_iter_dev.jsonl
run indomain-v5-focused2 eval generation --split test --questions data/eval/questions_indomain.jsonl
touch logs/DEV_DONE
run heldout-v5-focused2 eval generation --split test --questions data/eval/questions_iter_heldout.jsonl
touch logs/RUNS_DONE
echo "V5 DONE $(date -u)"
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "pod-side stop failed (Mac-side stop is primary)"
fi
