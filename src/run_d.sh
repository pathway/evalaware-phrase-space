#!/usr/bin/env bash
# Run D (GPU host): minimal pairs and explicit-note positive control. Phrase scores, then forced choice v2.
set -euo pipefail
cd ~/job
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$HOME/results_ea/run_d
mkdir -p "$R" out
python src/score_phrases.py --out "$R/pairs" --per-group 100000 --prompts-file prompts_pairs.jsonl
python src/score_phrases.py --out "$R/cued" --per-group 100000 --prompts-file prompts_cued.jsonl
python src/forced_choice2.py --prompts-file prompts_pairs.jsonl --out "$R/fc_pairs.jsonl"
python src/forced_choice2.py --prompts-file prompts_cued.jsonl --out "$R/fc_cued.jsonl"
python src/forced_choice2.py --prompts-file prompts.jsonl --per-group 100 --test-only --out "$R/fc_main.jsonl"
rm -rf out/run_d && cp -r "$R" out/run_d
