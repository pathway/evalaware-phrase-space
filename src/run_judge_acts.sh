#!/usr/bin/env bash
# GPU host: Qwen3-8B judge (validation, then labels for both steps), then activation caching.
set -euo pipefail
cd ~/job
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$HOME/results_ea/qwen3-8b
python src/judge_qwen.py --dir "$R" --validate 100
python src/cache_acts.py --out "$R/acts"
