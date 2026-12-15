#!/usr/bin/env bash
# PhoWhisper: tiếng dân tộc (hmn/bana/ede) -> văn bản tiếng Việt, ViEthSpeech (1 model chung 3 ngôn ngữ)
#   GPU=0 bash train_vieth.sh small
#   GPU=1 bash train_vieth.sh medium
# wandb (tuỳ chọn): export WANDB_API_KEY ngoài terminal rồi thêm --wandb_project vieth-s2t
set -euo pipefail
cd "$(dirname "$0")"
SIZE=${1:-small}
PY=/home/annd/.conda/envs/viet_asr/bin/python
export CUDA_VISIBLE_DEVICES=${GPU:-0} TRANSFORMERS_VERBOSITY=error PYTHONUNBUFFERED=1
mkdir -p logs
case $SIZE in
  small)  ARGS="--per_device_train_batch_size 16 --gradient_accumulation_steps 2 --learning_rate 2e-5 --num_train_epochs 8" ;;
  medium) ARGS="--per_device_train_batch_size 8 --gradient_accumulation_steps 4 --learning_rate 1e-5 --num_train_epochs 5 --gradient_checkpointing" ;;
  *) echo "size: small | medium"; exit 1 ;;
esac
$PY train.py --dataset_dir vieth --model_name vinai/PhoWhisper-$SIZE \
  --output_dir outputs_phowhisper_${SIZE}_vieth --language vietnamese --task transcribe \
  $ARGS --per_device_eval_batch_size 16 --warmup_steps 500 --bf16 \
  --dataloader_num_workers 8 --logging_steps 50 --top_k 3 \
  2>&1 | tee logs/train_${SIZE}_$(date +%F_%H%M).log
