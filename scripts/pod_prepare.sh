#!/usr/bin/env bash
# Get a fresh GPU pod from installed code to training-ready data. Logs go to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
U=".venv/bin/unnamed -e config/experiments/a40.yaml"

# Gemma is 16 GB, so fetch it while the data downloads.
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-E4B-it')" \
  > logs/model_download.log 2>&1 &
MODEL=$!

$U data download --training
$U data load --no-full-text
$U train prepare-retriever
$U train prepare-generator --split train
$U train prepare-generator --split test
.venv/bin/python scripts/smoke_generator.py
wait $MODEL
echo "PREPARE DONE"
