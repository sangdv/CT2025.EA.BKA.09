#!/usr/bin/env bash
set -euo pipefail

# ========= WANDB CONFIG =========
# Đặt API key trực tiếp ở đây hoặc export bên ngoài
# WANDB_API_KEY: export ngoài terminal, không ghi key vào file
# WANDB_PROJECT="dao-ASR"
# WANDB_RUN_NAME="pho-whs-small-lstv"

# # Nếu bạn đã export WANDB_API_KEY ngoài terminal thì bỏ qua phần này
# export WANDB_API_KEY
# export WANDB_PROJECT
# export WANDB_RUN_NAME

# ========= TRAINING =========
CUDA_VISIBLE_DEVICES=3 python train.py \
  --dataset_dir /home/nam/minhndn/align/vtv5_dao_whisper_hf_dataset \
  --model_name vinai/PhoWhisper-small \
  --output_dir /home/nam/minhndn/whisper_train/whisper_train/outputs_phowhisper_small_dao_vtv5 \
  --task transcribe \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 8 \
  --learning_rate 1e-5 \
  --num_train_epochs 100 \
  --warmup_steps 50 \
  --gradient_checkpointing \
  --fp16 
  # --wandb_project "$WANDB_PROJECT" \
  # --wandb_run "$WANDB_RUN_NAME"
