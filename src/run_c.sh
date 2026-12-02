#!/usr/bin/env bash
# Run C (GPU host): part 1 phrase scoring on benign FORTRESS prompts (confound control).
set -euo pipefail
cd ~/job
pip install -q "transformers==5.20.2" accelerate 2>&1 | tail -1
R=$HOME/results_ea/qwen3-8b-benign
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/score_phrases.py --model Qwen/Qwen3-8B --tag qwen3-8b-benign --out "$R" --per-group 100 --chunk 32 --prompts-file prompts_benign.jsonl
mkdir -p out_benign && cp -r "$R"/. out_benign/
