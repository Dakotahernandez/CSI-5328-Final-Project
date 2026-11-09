#!/usr/bin/env bash
# Run every answer experiment for the report on a GPU pod, then build one blind judging
# sheet. Needs the split question set and the trained models in artifacts/models/
# (see scripts/pod_sync.sh). Takes about an hour on an A40.
#
# 1. Dev questions: each trained Gemma version answers with the trained retriever, and
#    the one that answers the most answerable questions in the full pipeline is chosen
#    (ties: the most unanswerable ones declined). The rule is fixed here, before any
#    results, and the test questions play no part in it.
# 2. Test questions: base Gemma and the chosen version, with BM25 and the trained
#    retriever. The retriever's own test score was recorded once already
#    (artifacts/runs/20261108T202222Z_eval-retrieval.json) and is not rerun.
#
# To try it on other questions first: QUESTIONS=path bash scripts/pod_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs artifacts/judging
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
GEN="--set generation.backend=transformers"
BM25="--set retrieval.mode=bm25"
TRAINED="--set retrieval.mode=dense"
Q=${QUESTIONS:+--questions $QUESTIONS}

$U eval check-questions $Q

run() {
  local split=$1 label=$2 arms=$3
  shift 3
  $U $GEN "$@" eval generation $Q --split "$split" --arms "$arms" --label "$label"
}
adapter() { echo "--set generation.adapter=artifacts/models/generator_$1"; }

# 1. Choose the Gemma version on dev.
DEV_STARTED=$(mktemp)
versions=()
for v in v1 v2 v3; do
  [ -d "artifacts/models/generator_$v" ] || continue
  versions+=("$v")
  run dev "dev-$v-trained" full $TRAINED $(adapter "$v")
done
CHOSEN=$(.venv/bin/python - "$DEV_STARTED" <<'PY'
import json, sys
from pathlib import Path
started = Path(sys.argv[1]).stat().st_mtime
best = None
for path in sorted(Path("artifacts/runs").glob("*eval-generation.json")):
    if path.stat().st_mtime < started:
        continue
    results = json.loads(path.read_text())["results"]
    full = results["summary"]["full"]
    score = (full["answered_when_answerable"] or 0, full["declined_when_unanswerable"] or 0)
    version = results["label"].split("-")[1]
    print(f"dev {version}: answered {score[0]:.2f}, declined {score[1]:.2f}", file=sys.stderr)
    if best is None or score > best[0]:
        best = (score, version)
print(best[1])
PY
)
echo "Chosen on dev: $CHOSEN" | tee logs/chosen_version.txt

# 2. Final runs on test.
TEST_STARTED=$(mktemp)
run test base-bm25 alone,rag,full $BM25
run test base-trained rag,full $TRAINED
run test "$CHOSEN-trained" rag,full $TRAINED $(adapter "$CHOSEN")
run test "$CHOSEN-bm25" full $BM25 $(adapter "$CHOSEN")

runs=$(find artifacts/runs -name '*eval-generation.json' -newer "$TEST_STARTED" | sort)
$U eval judging-sheet $runs --out "artifacts/judging/sheet-$(date +%Y%m%d-%H%M).csv"
echo "EXPERIMENTS DONE"
