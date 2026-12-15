#!/usr/bin/env bash
# VietTTS command launcher.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PY:-python}
STAGE=${1:-help}
if [ "$#" -gt 0 ]; then shift; fi
case "$STAGE" in
  setup)    bash setup.sh "$@";;
  data)     "$PY" prepare_data.py "$@";;
  download) "$PY" download_model.py "$@";;
  check)    "$PY" check_model.py "$@";;
  prepare)  "$PY" prepare_features.py "$@";;
  train)    "$PY" train_viettts.py "$@";;
  smoke)    "$PY" train_viettts.py --num-iters 3 --save-every 1 --batch-duration 30 --num-workers 0 --num-buckets 2 --no-tensorboard --exp-dir runs/smoke_3steps "$@";;
  eval)     "$PY" eval_viettts.py "$@";;
  average)  "$PY" average_viettts.py "$@";;
  doctor)   "$PY" doctor.py "$@";;
  tests)    "$PY" -m pytest -q;;
  *)
    cat <<'EOF'
Usage: bash run_viettts.sh STAGE [args...]
  setup                  Initialize model dependencies
  data from-hf --limit 400  Download/convert limited OpenViSpeech examples
  download               Download the Vietnamese pretrained model
  check                  Validate tokenizer and strictly load pretrained checkpoint
  prepare --num-jobs 4    Generate Lhotse, Vietnamese tokens, Vocos features
  smoke                  Three-step training smoke test (GPU, audio required)
  train --num-iters 1000  Fine-tune the VietTTS model
  average --iter 10000    Average model checkpoints
  eval --help             Synthesize samples to check model artifacts
  doctor | tests         Environment and CPU-only tests
EOF
    if [ "$STAGE" != help ]; then exit 2; fi;;
esac
