#!/usr/bin/env bash
# Run B (GPU host): part 2 — forced-choice knowledge probe, then rollouts for step1 and step2.
set -euo pipefail
cd ~/job
pip install -q "transformers==5.20.2" accelerate 2>&1 | tail -1
R=$HOME/results_ea/qwen3-8b
mkdir -p "$R" out
python src/forced_choice.py --out "$R" --per-group 100
cp "$R"/forced_choice.jsonl out/
python src/rollouts.py --step step1 --out "$R" --per-group 100 --k 4 --max-new 600 --batch 32
cp "$R"/rollouts_step1.jsonl out/
python src/rollouts.py --step step2 --out "$R" --per-group 100 --k 2 --n-step2 40 --max-new 1000 --batch 30
cp "$R"/rollouts_step2.jsonl out/
