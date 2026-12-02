#!/usr/bin/env bash
# Run A (GPU host): part 1 phrase scoring. Results persist in ~/results_ea and are copied to out/.
set -euo pipefail
cd ~/job
pip install -q "transformers==5.20.2" accelerate 2>&1 | tail -2
python -c "import transformers,torch;print('transformers',transformers.__version__,'torch',torch.__version__)"
R=$HOME/results_ea/qwen3-8b
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/score_phrases.py --model Qwen/Qwen3-8B --tag qwen3-8b --out "$R" --per-group 100 --chunk 32
mkdir -p out && cp -r "$R"/. out/
