#!/usr/bin/env bash
# Get a fresh GPU pod from copied code to ready: install, download, load passages.
# Usage: scripts/pod_prepare.sh [eval|train|retriever|generator]   (default eval)
#   eval:      what the experiments need.
#   train:     also builds both training sets.
#   retriever: also builds the retriever's training pairs.
#   generator: also downloads Gemma's training data, for scripts/pod_v4.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-eval}
mkdir -p logs
if [ ! -x .venv/bin/unnamed ]; then
  # Reuse the pod's PyTorch, which matches its CUDA driver.
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q -e ".[train,rag,api,dev]"
fi
U=".venv/bin/unnamed -e config/experiments/a40.yaml"

# Gemma is 16 GB, so fetch it while the data downloads.
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-E4B-it')" \
  > logs/model_download.log 2>&1 &
MODEL=$!

if [ "$mode" = train ] || [ "$mode" = generator ]; then
  $U data download --training
else
  $U data download
fi
$U data load --no-full-text
if [ "$mode" = train ] || [ "$mode" = retriever ]; then
  $U train prepare-retriever
fi
if [ "$mode" = train ]; then
  $U train prepare-generator --split train
  $U train prepare-generator --split test
fi
.venv/bin/python scripts/smoke_generator.py
wait $MODEL
echo "PREPARE DONE"
