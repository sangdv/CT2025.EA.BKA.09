#!/usr/bin/env bash
# Seamless-M4T-medium: tiếng dân tộc (hmn/bana/ede) -> văn bản tiếng Việt, ViEthSpeech
# wandb (tuỳ chọn): export WANDB_API_KEY ngoài terminal, không ghi key vào file
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export WANDB_PROJECT=${WANDB_PROJECT:-vieth-s2t}
export WANDB_RUN_NAME=${WANDB_RUN_NAME:-seamless-medium-vieth}
mkdir -p logs
/home/annd/.conda/envs/viet_asr/bin/python -u train.py 2>&1 | tee ./logs/train_$(date +%F_%H%M).log
