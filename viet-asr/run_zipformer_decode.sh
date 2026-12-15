#!/usr/bin/env bash
# Decode Zipformer fine-tune: best dev loss quanh epoch 3-4 -> avg (2..4); thêm cuối cùng (8..10) để so.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=$PWD/icefall:$PWD/icefall/egs/librispeech/ASR/zipformer:${PYTHONPATH:-}
PY=${PY:-python}  # đặt PY=/đường/dẫn/python nếu không kích hoạt env
L=pretrained/zipformer_vi/lang
for cfg in "4 2" "10 3"; do
  set -- $cfg; E=$1; A=$2
  for m in greedy_search modified_beam_search; do
    CUDA_VISIBLE_DEVICES=0 $PY zipformer_recipe/decode.py --bpe-model $L/bpe.model --lang-dir $L \
      --manifest-dir data/fbank/zipformer --enable-musan False --num-workers 8 \
      --exp-dir zipformer_recipe/exp_ft --epoch $E --avg $A --use-averaged-model True \
      --max-duration 600 --decoding-method $m --beam-size 4 --test-sets dev,test
    tag=$([[ $m == greedy_search ]] && echo greedy || echo beam4)
    for s in dev test; do
      f=$(ls zipformer_recipe/exp_ft/$m/recogs-$s-epoch-${E}_avg-${A}*use-averaged-model*.txt 2>/dev/null | head -1)
      [[ -z $f ]] && f=$(ls -t zipformer_recipe/exp_ft/$m/recogs-$s-epoch-${E}_avg-${A}*.txt | head -1)
      $PY zipformer_to_results.py $f zipformer_ft_e${E}avg${A}_${tag}$([[ $s == dev ]] && echo _dev) --split $s
    done
  done
done
$PY rescore.py
echo zipformer decode done
