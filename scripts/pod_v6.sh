#!/usr/bin/env bash
# v6 of the answer model (2026-12-05): v5's recipe with a stronger teacher.
# Teacher: Qwen2.5-32B-Instruct (Apache-2.0), loaded in 4-bit, writes the training targets
# with the "focused2" prompt for the same 3,000 training questions and 10 sources as v5.
# The same filters keep only supported targets; Gemma 4 E4B is LoRA-trained on them with the
# v4 recipe and train.generator.prompt=focused2. Training questions only; never dev or held-out.
# Then v6 on dev + in-domain, then held-out. Needs a large disk (the teacher is ~65 GB).
# Create the pod with the "ai-slides-results" network volume attached when possible:
# each step is saved there by scripts/pod_save.sh, then copied to the Mac.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=NO
TEACHER=${TEACHER:-Qwen/Qwen2.5-32B-Instruct}
# 4-bit loading needs bitsandbytes, which the project's train extras don't include.
.venv/bin/python -c "import bitsandbytes" 2>/dev/null || .venv/bin/pip install -q bitsandbytes
# One download; on a rate-limit error this stops instead of retrying in a loop.
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$TEACHER')" \
  > logs/teacher_download.log 2>&1 || { echo "TEACHER DOWNLOAD FAILED (see logs/teacher_download.log)"; touch logs/RUNS_DONE; exit 1; }
export HF_HUB_OFFLINE=1
T=".venv/bin/unnamed -e config/experiments/a40.yaml"
V6T="--set generation.backend=transformers --set train.generator.targets=distilled --set train.generator.prompt=focused2 --set train.generator.sources=10 --set train.generator.max_length=4096 --set train.generator.examples=data/processed/generator/train-distilled-v6.jsonl --set train.generator.output=artifacts/models/generator_v6"
[ -f data/processed/generator/distill-replies.jsonl ] && mv data/processed/generator/distill-replies.jsonl data/processed/generator/distill-replies-old.jsonl
[ -f data/processed/generator/train-distilled-v6.jsonl ] || \
  $T $V6T --set generation.model=$TEACHER --set generation.quantize_4bit=true --set generation.max_new_tokens=512 \
    train distill-answers --limit "${LIMIT:-3000}" --batch-size "${BATCH:-16}" --out train-distilled-v6.jsonl
cp data/processed/generator/distill-replies.jsonl data/processed/generator/distill-replies-v6.jsonl 2>/dev/null
bash scripts/pod_save.sh
if [ ! -f artifacts/models/generator_v6/adapter_config.json ]; then
  for try in 1 2 3; do $T $V6T train generator && break; echo "RETRY $try"; sleep 15; done
fi
[ -f artifacts/models/generator_v6/adapter_config.json ] || { echo "v6 did not train" >&2; touch logs/RUNS_DONE; exit 1; }
tar czf artifacts/runs/generator_v6_adapter.tgz --exclude checkpoints artifacts/models/generator_v6
bash scripts/pod_save.sh

U=".venv/bin/unnamed -e config/experiments/corpus2026.yaml"
BASE="--set generation.backend=transformers --set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever_bge_hn --set eval.generation_sample=1000 --set generation.prompt=focused2 --set generation.adapter=artifacts/models/generator_v6"
run() { local label=$1; shift; $U $BASE "$@" --arms full --label "$label" || echo "FAILED $label"; bash scripts/pod_save.sh; }
run dev-v6-focused2 eval generation --split dev --questions data/eval/questions_iter_dev.jsonl
run indomain-v6-focused2 eval generation --split test --questions data/eval/questions_indomain.jsonl
touch logs/DEV_DONE
run heldout-v6-focused2 eval generation --split test --questions data/eval/questions_iter_heldout.jsonl
touch logs/RUNS_DONE
echo "V6 DONE $(date -u)"
if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "pod-side stop failed (Mac-side stop is primary)"
fi
