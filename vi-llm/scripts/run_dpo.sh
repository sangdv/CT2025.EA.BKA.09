#!/usr/bin/env bash
# Căn chỉnh theo ưu tiên (DPO) từ mô hình chat. Ví dụ: bash scripts/run_dpo.sh
set -euo pipefail
NGPU=${NGPU:-4}
accelerate launch --num_processes "$NGPU" -m villm dpo --config configs/dpo_example.yaml "$@"
python -m villm merge --base checkpoints/vi-llama2-7b-chat-260628 \
       --adapter checkpoints/vi-llama2-7b-chat-dpo-lora --output checkpoints/vi-llama2-7b-chat-dpo
