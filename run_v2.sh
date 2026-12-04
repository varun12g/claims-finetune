#!/bin/sh
# v2 pipeline: train -> fuse -> evaluate on the unchanged test set
set -e
export PATH="$HOME/.local/bin:$PATH"
uv run python -m mlx_lm lora -c lora_config_v2.yaml > results/train_v2.log 2>&1
uv run python -m mlx_lm fuse --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --adapter-path adapters_v2 --save-path fused_model_v2 > /dev/null 2>&1
uv run python evaluate.py --name finetuned_v2_fused --model fused_model_v2 > results/finetuned_v2_fused.log 2>&1
tail -1 results/finetuned_v2_fused.log
