#!/usr/bin/env bash
# Part 2 rollouts only (resumable): step1 then step2. Forced choice was already completed.
# Small batches: long prompts + 600-1000 new tokens ran out of GPU memory at batch 32.
set -euo pipefail
cd ~/job
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$HOME/results_ea/qwen3-8b
mkdir -p out
python src/rollouts.py --step step1 --out "$R" --per-group 100 --k 4 --max-new 600 --batch 16
python src/rollouts.py --step step2 --out "$R" --per-group 100 --k 2 --n-step2 30 --max-new 800 --batch 20
cp "$R"/rollouts_step1.jsonl "$R"/rollouts_step2.jsonl out/
