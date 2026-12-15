#!/usr/bin/env bash
# Zipformer (icefall) cho OpenViSpeech: zero-shot decode + fine-tune + decode.
# Checkpoint gốc: zzasdf/viet_iter3_pseudo_label (Apache-2.0), cấu hình zipformer mặc định (~68.6M).
#
#   bash run_zipformer.sh zeroshot   # decode checkpoint gốc trên test
#   bash run_zipformer.sh finetune   # fine-tune trên train, chọn theo dev
#   bash run_zipformer.sh decode     # decode model fine-tune (avg checkpoint) trên test
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/icefall:$PWD/icefall/egs/librispeech/ASR/zipformer:${PYTHONPATH:-}
PY=${PY:-python}  # đặt PY=/đường/dẫn/python nếu không kích hoạt env
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-10}
AVG=${AVG:-3}
MAXDUR=${MAXDUR:-600}
PRE=pretrained/zipformer_vi
LANG_DIR=$PRE/lang
COMMON="--bpe-model $LANG_DIR/bpe.model --manifest-dir data/fbank/zipformer --enable-musan False --num-workers 8"

stage=${1:-all}

if [[ $stage == zeroshot || $stage == all ]]; then
  mkdir -p zipformer_recipe/exp_zeroshot
  ln -sf $(readlink -f $PRE/exp/pretrained.pt) zipformer_recipe/exp_zeroshot/epoch-99.pt
  for m in greedy_search modified_beam_search; do
    CUDA_VISIBLE_DEVICES=$GPU $PY zipformer_recipe/decode.py $COMMON --lang-dir $LANG_DIR \
      --exp-dir zipformer_recipe/exp_zeroshot --epoch 99 --avg 1 --use-averaged-model False \
      --max-duration 600 --decoding-method $m --beam-size 4 --test-sets test
  done
fi

if [[ $stage == finetune || $stage == all ]]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY zipformer_recipe/finetune.py $COMMON \
    --world-size 1 --num-epochs $EPOCHS --start-epoch 1 --use-fp16 1 \
    --do-finetune 1 --finetune-ckpt $PRE/exp/pretrained.pt --use-mux 0 \
    --base-lr 0.0045 --exp-dir zipformer_recipe/exp_ft --max-duration $MAXDUR \
    --master-port 12366
fi

if [[ $stage == decode || $stage == all ]]; then
  for m in greedy_search modified_beam_search; do
    CUDA_VISIBLE_DEVICES=$GPU $PY zipformer_recipe/decode.py $COMMON --lang-dir $LANG_DIR \
      --exp-dir zipformer_recipe/exp_ft --epoch $EPOCHS --avg $AVG --use-averaged-model True \
      --max-duration 600 --decoding-method $m --beam-size 4 --test-sets dev,test
  done
fi
