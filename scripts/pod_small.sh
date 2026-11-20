#!/usr/bin/env bash
# How small can the answer model get and stay grounded? Distill base Gemma 4 E4B's
# grounded answers into smaller students, and test each one untrained and trained.
# Needs the pod set up with: scripts/pod_sync.sh HOST PORT generator
#
# The plan is fixed here, before any result (docs/training-log.md, "Small students plan"):
# 1. Teacher: base E4B answers the first 5,000 training prompts; the v4 filters pick the
#    targets (a larger set than v4's 3,000 rows, since small models need more data).
# 2. Each student trains 2 epochs with LoRA, keeping a checkpoint after each.
# 3. Dev questions choose the epoch, by a rule fixed below. Test questions never do.
# 4. Test, near-miss and in-domain questions: each student untrained and chosen.
# 5. One blind judging sheet of the test-question answers.
# Writes logs/small.log.
#
# To run students on several pods at once: one pod is the teacher (the default) and
# trains its students; on the others set TEACHER=0 and STUDENTS to their share, and
# UNNAMED_RUN_TAG to a name for the pod. Those pods run their untrained tests first,
# then wait until the teacher's training file is copied in.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
# GEN_EXTRA adds generation settings, e.g. --set generation.merge_adapter=false.
GEN="--set generation.backend=transformers ${GEN_EXTRA:-}"
MINILM="--set retrieval.mode=dense --set retrieval.dense_model=artifacts/models/retriever"
DATA=data/processed/generator/train-distilled-5000.jsonl
INDOMAIN=data/eval/questions_indomain.jsonl
STUDENTS=${STUDENTS:-"e2b:google/gemma-4-E2B-it qwen1.7b:Qwen/Qwen3-1.7B qwen0.6b:Qwen/Qwen3-0.6B"}
STARTED=$(mktemp)

# 1. A stopped run picks up from the replies already saved.
if [ "${TEACHER:-1}" = 1 ] && [ ! -f "$DATA" ]; then
  $U $GEN --set train.generator.targets=distilled --set generation.max_new_tokens=512 \
    train distill-answers --limit 5000 --batch-size "${BATCH:-16}" --out "$(basename "$DATA")"
fi

run() {
  local label=$1 settings=$2
  shift 2
  $U $GEN $settings eval generation "$@" --arms full --label "$label"
}

# Untrained first: they need no training data, so a pod that isn't the teacher can start.
for student in $STUDENTS; do
  tag=${student%%:*} model=${student#*:}
  MODEL="--set generation.model=$model"
  run "dev-$tag-base" "$MINILM $MODEL" --split dev
  run "$tag-base" "$MINILM $MODEL" --split test
  run "nearmiss-$tag-base" "$MINILM $MODEL" --split test --sources near-miss
  run "indomain-$tag-base" "$MINILM $MODEL" --split test --questions "$INDOMAIN"
done
until [ -f "$DATA" ]; do echo "Waiting for $DATA"; sleep 30; done

for student in $STUDENTS; do
  tag=${student%%:*} model=${student#*:}
  out=artifacts/models/student_$tag
  MODEL="--set generation.model=$model"

  # 2. Skipped if this student is already trained.
  if [ ! -f "$out/adapter_config.json" ]; then
    $U $MODEL --set train.generator.targets=distilled --set train.generator.examples=$DATA \
      --set train.generator.output=$out --set train.generator.epochs=2 \
      --set train.generator.save_each_epoch=true train generator
  fi
  first=$(ls -d "$out"/checkpoints/checkpoint-* | sort -t- -k2 -n | head -1)

  # 3. Dev: after epoch 1, after epoch 2 (untrained ran above).
  run "dev-$tag-e1" "$MINILM $MODEL --set generation.adapter=$first" --split dev
  run "dev-$tag-e2" "$MINILM $MODEL --set generation.adapter=$out" --split dev
  # The rule: the epoch whose full-system answers give the most grounded answering,
  # (share of answerable questions answered) x (mean source support of the answers);
  # ties go to more unanswerable questions declined, then to the earlier epoch.
  chosen=$(.venv/bin/python - "$tag" "$first" "$out" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean
from unnamed.config import load_config
from unnamed.verify.support import answer_support
tag, first, final = sys.argv[1:]
pattern = load_config().verify.citation_markers.pattern
latest = {}
for path in sorted(Path("artifacts/runs").glob("*eval-generation.json")):
    results = json.loads(path.read_text())["results"]
    if results["label"] in (f"dev-{tag}-e1", f"dev-{tag}-e2"):
        latest[results["label"]] = results
scores = []
for epoch, adapter in (("e1", first), ("e2", final)):
    results = latest[f"dev-{tag}-{epoch}"]
    full = results["summary"]["full"]
    shown = [i for i in results["items"] if i["status"] == "answered"]
    support = mean(
        answer_support(i["answer"], {s["passage_id"]: s["text"] for s in i["sources"]}, pattern).mean or 0
        for i in shown
    ) if shown else 0.0
    score = ((full["answered_when_answerable"] or 0) * support,
             full["declined_when_unanswerable"] or 0, -int(epoch[1]))
    print(f"{tag} {epoch}: answered {full['answered_when_answerable']}, support {support:.2f}, "
          f"declined {full['declined_when_unanswerable']}", file=sys.stderr)
    scores.append((score, epoch, adapter))
best = max(scores)
print(f"{best[1]} {best[2]}")
PY
)
  epoch=${chosen%% *} adapter=${chosen#* }
  echo "Chosen on dev for $tag: $epoch ($adapter)" | tee -a logs/chosen_small.txt
  CHOSEN="--set generation.adapter=$adapter"

  # 4. Test, near miss and in-domain, trained.
  run "$tag-trained" "$MINILM $MODEL $CHOSEN" --split test
  run "nearmiss-$tag-trained" "$MINILM $MODEL $CHOSEN" --split test --sources near-miss
  run "indomain-$tag-trained" "$MINILM $MODEL $CHOSEN" --split test --questions "$INDOMAIN"
done

# 5. Only the test-question runs go on the sheet; dev runs chose the epoch.
runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort \
  | xargs grep -L '"split": "dev"')
$U eval judging-sheet $runs --out "artifacts/judging/small-$(date +%Y%m%d-%H%M).csv"
echo "SMALL DONE"
