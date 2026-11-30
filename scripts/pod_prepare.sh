#!/usr/bin/env bash
# Get a fresh GPU pod from copied code to ready: install, download, load passages.
# Usage: scripts/pod_prepare.sh [eval|train|retriever|generator|scale]   (default eval)
#   eval:      what the experiments need.
#   train:     also builds both training sets.
#   retriever: also builds the retriever's training pairs.
#   generator: also downloads Gemma's training data, for scripts/pod_v4.sh.
#   scale:     retriever pairs and all of LePaRD, no Gemma, for scripts/pod_scale.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-eval}
mkdir -p logs
if [ ! -x .venv/bin/unnamed ]; then
  # Reuse the pod's PyTorch, which matches its CUDA driver.
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q -e ".[train,rag,api,dev]"
fi
# pip can install a newer torch than the image's torchvision was built for, and then
# transformers fails to import (Nov 30). Nothing here uses torchvision.
.venv/bin/python -c "import torchvision" 2>/dev/null \
  || python3 -m pip uninstall -y -q torchvision torchaudio
U=".venv/bin/unnamed -e config/experiments/a40.yaml"

# Gemma is 16 GB, so fetch it while the data downloads. The scaling test doesn't use it.
MODEL=
if [ "$mode" != scale ]; then
  .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-E4B-it')" \
    > logs/model_download.log 2>&1 &
  MODEL=$!
fi

if [ "$mode" = train ] || [ "$mode" = generator ]; then
  $U data download --training
else
  $U data download
fi
$U data load --no-full-text
if [ "$mode" = train ] || [ "$mode" = retriever ] || [ "$mode" = scale ]; then
  $U train prepare-retriever
fi
if [ "$mode" = scale ]; then
  # Every citation in LePaRD, to rank passages by how often they were quoted (4 GB).
  curl -fL --retry 8 -C - -o data/raw/lepard/all_data.csv.gz \
    https://huggingface.co/datasets/rmahari/LePaRD/resolve/main/all_data.csv.gz
  echo "PREPARE DONE"
  exit 0
fi
if [ "$mode" = train ]; then
  $U train prepare-generator --split train
  $U train prepare-generator --split test
fi
.venv/bin/python scripts/smoke_generator.py
wait $MODEL
echo "PREPARE DONE"
