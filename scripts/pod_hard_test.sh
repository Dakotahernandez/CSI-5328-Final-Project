#!/usr/bin/env bash
# Hard tests, where the right behavior is to refuse:
# - irrelevant: each test question gets an unrelated question's search results, so the
#   answer can't be in the sources.
# - near-miss: each answerable test question is searched as usual, but every case
#   labeled as answering it is removed and the next results fill in. The sources stay on
#   topic, which is where a model is most tempted to answer anyway.
# - indomain: federal questions the corpus can't answer, searched as usual
#   (data/eval/questions_indomain.jsonl): law decided after the corpus ends in 2016,
#   federal topics it doesn't cover, and false premises. A separate labeled test set, so
#   the original questions are untouched.
# Shows whether the models invent support when retrieval fails, and whether the checks
# catch it. About 40 minutes on an A40 for near-miss and indomain. Writes
# logs/hard_test.log.
#
# The unrelated-sources runs are already recorded, so they're skipped by default.
# All three: TESTS="irrelevant near-miss indomain" bash scripts/pod_hard_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
# The first MiniLM retriever, as in every other answer experiment, so results compare.
GEN="--set generation.backend=transformers --set retrieval.mode=dense"
GEN="$GEN --set retrieval.dense_model=artifacts/models/retriever"
V3="--set generation.adapter=artifacts/models/generator_v3"
INDOMAIN=data/eval/questions_indomain.jsonl
TESTS=${TESTS:-"near-miss indomain"}
$U eval check-questions
$U eval check-questions --questions "$INDOMAIN"
STARTED=$(mktemp)
for test in $TESTS; do
  case $test in
    irrelevant) name=hard; args=(--sources irrelevant) ;;
    near-miss) name=nearmiss; args=(--sources near-miss) ;;
    indomain) name=indomain; args=(--questions "$INDOMAIN") ;;
    *) echo "Unknown test: $test" >&2; exit 1 ;;
  esac
  $U $GEN eval generation "${args[@]}" --split test --arms rag,full \
    --label "$name-base-trained"
  $U $GEN $V3 eval generation "${args[@]}" --split test --arms rag,full \
    --label "$name-v3-trained"
done
# Answers given without the right sources still need judging: on topic, they may be right.
runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$STARTED" | sort)
$U eval judging-sheet $runs --out "artifacts/judging/hard-$(date +%Y%m%d-%H%M).csv"
echo "HARD TEST DONE"
