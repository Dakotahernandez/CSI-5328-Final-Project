#!/usr/bin/env bash
# Send this Mac's code, trained models, and question set to a GPU pod, then prepare it.
# Usage: scripts/pod_sync.sh HOST PORT [eval|train|retriever|generator]
#   e.g. scripts/pod_sync.sh 194.68.245.236 22194
# Then on the pod:  cd /workspace/project && bash scripts/pod_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
host=$1 port=$2 mode=${3:-eval}
pod() {
  ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
    -i ~/.ssh/id_ed25519 -p "$port" "root@$host" "$@"
}
export COPYFILE_DISABLE=1

pod "mkdir -p /workspace/project"
# The pod gets no .git, so run records there read the revision from this file.
dirty=$([ -n "$(git status --porcelain)" ] && echo true || echo false)
printf '{"commit": "%s", "dirty": %s}\n' "$(git rev-parse --short HEAD)" "$dirty" > .revision.json
tar czf - --no-mac-metadata \
  --exclude .git --exclude .venv --exclude frontend/node_modules --exclude frontend/dist \
  --exclude data/raw --exclude data/processed --exclude 'data/unnamed.db*' \
  --exclude artifacts/models --exclude artifacts/vectors --exclude artifacts/scale \
  --exclude '__pycache__' \
  --exclude '*.egg-info' --exclude .pytest_cache --exclude .ruff_cache --exclude .DS_Store . \
  | pod "tar xzf - -C /workspace/project"
models=()
for name in retriever retriever_bge_hn generator_v1 generator_v2 generator_v3 generator_v4; do
  [ -d "artifacts/models/$name" ] && models+=("artifacts/models/$name")
done
if [ ${#models[@]} -gt 0 ]; then
  tar czf - --no-mac-metadata --exclude checkpoints "${models[@]}" \
    | pod "tar xzf - -C /workspace/project"
fi
echo "Sent code and models: ${models[*]:-none}"
# The questions base Gemma wrote for each training paragraph took a GPU to make.
# Base E4B's saved replies rebuild round 1's distilled training file without a rerun
# (round 2, variant A).
questions=data/processed/generator/questions-train.jsonl
replies=data/processed/generator/distill-replies.jsonl
if [ "$mode" = generator ]; then
  for file in "$questions" "$replies"; do
    [ -f "$file" ] || continue
    tar czf - --no-mac-metadata "$file" | pod "tar xzf - -C /workspace/project"
    echo "Sent $file"
  done
fi
pod "cd /workspace/project && bash scripts/pod_prepare.sh $mode"
