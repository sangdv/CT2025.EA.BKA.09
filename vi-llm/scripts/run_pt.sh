#!/usr/bin/env bash
# Tiền huấn luyện tiếp tục trên 1 máy 4 GPU (DeepSpeed ZeRO-2). Ví dụ: bash scripts/run_pt.sh
set -euo pipefail
NGPU=${NGPU:-4}
torchrun --nnodes 1 --nproc_per_node "$NGPU" -m villm pt --config configs/pt_260615.yaml "$@"
# Gộp LoRA thành mô hình hoàn chỉnh
python -m villm merge --base meta-llama/Llama-2-7b-hf \
       --adapter checkpoints/vi-llama2-7b-260615-lora --output checkpoints/vi-llama2-7b-260615
