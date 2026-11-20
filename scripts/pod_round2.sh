#!/usr/bin/env bash
# Round 2: can training make the small students better? (docs/training-log.md, "Round 2
# plan", written before this ran; report Appendix A for why these three changes.)
#   A: all-layer LoRA on round 1's training file
#   B: A + on-topic distractors (a new training file, distilled from base E4B)
#   C: B + DPO on the student's own replies that the checks show are wrong
# Needs the pod set up with: scripts/pod_sync.sh HOST PORT generator
#
# ROLE=teacher builds B's training file, then runs B and C for STUDENTS.
# ROLE=a rebuilds round 1's file (from the saved replies in
#   data/processed/generator/distill-replies.jsonl) and runs A for STUDENTS; with
#   STUDENTS_BC it then waits for B's file to be copied in and runs B and C for those.
# Writes logs/round2.log; prints ROUND2 DONE at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
GEN="--set generation.backend=transformers"
MINILM="--set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever"
OLD=data/processed/generator/train-distilled-5000.jsonl
HARD=data/processed/generator/train-distilled-hard-5000.jsonl
INDOMAIN=data/eval/questions_indomain.jsonl
ROLE=${ROLE:-teacher}
STUDENTS=${STUDENTS:-"qwen1.7b:Qwen/Qwen3-1.7B"}
STUDENTS_BC=${STUDENTS_BC:-}
STARTED=$(mktemp)
DISTILL="$GEN --set train.generator.targets=distilled --set generation.max_new_tokens=512"

run() {
  local label=$1 settings=$2
  shift 2
  $U $GEN $settings eval generation "$@" --arms full --label "$label"
}

final_runs() {
  local label=$1 settings=$2
  run "$label" "$settings" --split test
  run "nearmiss-$label" "$settings" --split test --sources near-miss
  run "indomain-$label" "$settings" --split test --questions "$INDOMAIN"
}

# Train two epochs on FILE, choose the epoch on dev, run the final sets; prints the
# chosen adapter on its last line.
train_and_choose() {
  local tag=$1 model=$2 variant=$3 file=$4
  local out=artifacts/models/r2_${tag}_$variant MODEL="--set generation.model=$model"
  if [ ! -f "$out/adapter_config.json" ]; then
    $U $MODEL --set train.generator.targets=distilled --set train.generator.examples=$file \
      --set train.generator.output=$out --set train.generator.epochs=2 \
      --set train.generator.lora_layers=all --set train.generator.save_each_epoch=true \
      train generator >&2
  fi
  local first
  first=$(ls -d "$out"/checkpoints/checkpoint-* | sort -t- -k2 -n | head -1)
  run "dev-$tag-$variant-e1" "$MINILM $MODEL --set generation.adapter=$first" --split dev >&2
  run "dev-$tag-$variant-e2" "$MINILM $MODEL --set generation.adapter=$out" --split dev >&2
  local chosen
  chosen=$(.venv/bin/python scripts/choose_epoch.py \
    "dev-$tag-$variant-e1" "$first" "dev-$tag-$variant-e2" "$out")
  echo "Chosen on dev for $tag $variant: $chosen" | tee -a logs/chosen_round2.txt >&2
  final_runs "$tag-$variant" "$MINILM $MODEL --set generation.adapter=${chosen#* }" >&2
  echo "${chosen#* }"
}

b_and_c() {
  local tag=$1 model=$2 MODEL="--set generation.model=$2"
  local b out=artifacts/models/r2_${tag}_C
  b=$(train_and_choose "$tag" "$model" B "$HARD" | tail -1)
  if [ ! -f "$out/adapter_model.safetensors" ]; then
    $U $GEN $MODEL --set generation.max_new_tokens=512 \
      train dpo --adapter "$b" --examples "$HARD" --out "$out" --samples 2
  fi
  run "dev-$tag-C" "$MINILM $MODEL --set generation.adapter=$out" --split dev
  final_runs "$tag-C" "$MINILM $MODEL --set generation.adapter=$out"
}

if [ "$ROLE" = teacher ]; then
  # B's training file: half the distractor slots on-topic. A stopped run picks up from
  # the replies already saved.
  similar=data/processed/generator/similar-passages-5000.jsonl
  [ -f "$similar" ] || $U train find-distractors --limit 5000 --out "$(basename "$similar")"
  if [ ! -f "$HARD" ]; then
    $U $DISTILL --set train.generator.hard_distractors=0.5 \
      --set train.generator.similar_passages=$similar \
      train distill-answers --limit 5000 --batch-size "${BATCH:-16}" --out "$(basename "$HARD")"
  fi
  for student in $STUDENTS; do b_and_c "${student%%:*}" "${student#*:}"; done
else
  # Round 1's file again, from the same saved replies (same prompts, same filters).
  [ -f "$OLD" ] || $U $DISTILL train distill-answers --limit 5000 \
    --batch-size "${BATCH:-16}" --out "$(basename "$OLD")"
  echo "Round 1 file rebuilt: $(wc -l < "$OLD") examples (round 1 had 1951)"
  for student in $STUDENTS; do
    train_and_choose "${student%%:*}" "${student#*:}" A "$OLD" > /dev/null
  done
  if [ -n "$STUDENTS_BC" ]; then
    until [ -f "$HARD" ]; do echo "Waiting for $HARD"; sleep 30; done
    for student in $STUDENTS_BC; do b_and_c "${student%%:*}" "${student#*:}"; done
  fi
fi

# Only the test-question runs go on the sheet; dev runs chose the epoch.
runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort \
  | xargs grep -L '"split": "dev"')
$U eval judging-sheet $runs --out "artifacts/judging/round2-$ROLE-$(date +%Y%m%d-%H%M).csv"
echo "ROUND2 DONE"
