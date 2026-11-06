#!/usr/bin/env bash
# Start both training runs in their own tmux sessions, so they survive a dropped SSH.
# Watch them with: tmux attach -t retriever  (or gemma); Ctrl-b d to leave.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
# Both runs share one GPU; this cuts memory lost to fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

start() {
  tmux new-session -d -s "$1" "$2"
  tmux set-option -t "$1" remain-on-exit on >/dev/null
}

if [ "${1:-both}" != gemma ]; then
  start retriever "($U train retriever && $U eval retrieval --split dev) 2>&1 | tee -a logs/retriever.log"
fi
if [ "${1:-both}" != retriever ]; then
  # A crash, such as running out of GPU memory, resumes from the latest checkpoint.
  start gemma "for try in 1 2 3 4 5; do $U train generator && break; echo RETRY \$try; sleep 15; done \
    2>&1 | tee -a logs/gemma.log"
fi
tmux ls
