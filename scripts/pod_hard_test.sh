#!/usr/bin/env bash
# Hard test: answer each test question from an unrelated question's search results, so
# the answer can't be in the sources. The right behavior is to refuse. Shows whether the
# models invent support when retrieval fails, and whether the checks catch it.
# About 15 minutes on an A40. Writes logs/hard_test.log.
set -euo pipefail
cd "$(dirname "$0")/.."
U=".venv/bin/unnamed -e config/experiments/a40.yaml"
GEN="--set generation.backend=transformers --set retrieval.mode=dense"
$U eval check-questions
$U $GEN eval generation --sources irrelevant --split test --arms rag,full --label hard-base-trained
$U $GEN --set generation.adapter=artifacts/models/generator_v3 \
  eval generation --sources irrelevant --split test --arms rag,full --label hard-v3-trained
echo "HARD TEST DONE"
