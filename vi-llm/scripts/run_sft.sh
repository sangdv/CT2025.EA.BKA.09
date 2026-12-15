#!/usr/bin/env bash
# Tinh chỉnh có giám sát rồi gộp LoRA. Ví dụ: bash scripts/run_sft.sh
set -euo pipefail
NGPU=${NGPU:-4}
torchrun --nnodes 1 --nproc_per_node "$NGPU" -m villm sft --config configs/sft_260628.yaml "$@"
python -m villm merge --base checkpoints/vi-llama2-7b-260615 \
       --adapter checkpoints/vi-llama2-7b-chat-260628-lora --output checkpoints/vi-llama2-7b-chat-260628
