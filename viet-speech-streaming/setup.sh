#!/usr/bin/env bash
# Install pinned ASR and TTS inference sources, without altering existing model files.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

NAM_REF="ee5f109f3295ccdcb792364053b7be602ee24fa5"
ZIPVOICE_REF="2f7326fbfe999a3ad179e3f1af82a424d4a62819"
ICEFALL_REF="380850824ac01049cedcc6cd667fdbc6fd372496"

fetch_source() {
  local name="$1" repo="$2" revision="$3" marker="$4"
  local dest="$PWD/deps/$name"
  local external=""
  if [[ "$name" == "VietASR" ]]; then external="${VIETASR_ROOT:-}"; fi
  if [[ "$name" == "ZipVoice" ]]; then external="${ZIPVOICE_ROOT:-}"; fi
  if [[ "$name" == "icefall" ]]; then external="${ICEFALL_DIR:-}"; fi
  if [[ -n "$external" && -f "$external/$marker" ]]; then
    echo "$name: using existing source at $external"
    return
  fi
  if [[ -f "$dest/$marker" ]]; then
    echo "$name: source is ready."
    return
  fi
  if [[ -e "$dest" ]]; then
    echo "ERROR: Incomplete dependency at $dest. Inspect or remove it before retrying." >&2
    exit 1
  fi
  local tmp
  tmp=$(mktemp -d "$PWD/deps/.download.XXXXXXXX")
  echo "Fetching $name source (once)..."
  git -C "$tmp" init --quiet
  git -C "$tmp" remote add origin "$repo"
  # Fetch the known revision and verify it before moving it into the project.
  if ! git -C "$tmp" fetch --quiet --depth 1 origin "$revision"; then
    echo "ERROR: Cannot fetch $name ($revision)" >&2
    rm -rf "$tmp"
    exit 1
  fi
  git -C "$tmp" checkout --quiet --detach FETCH_HEAD
  if [[ "$(git -C "$tmp" rev-parse HEAD)" != "$revision" || ! -f "$tmp/$marker" ]]; then
    echo "ERROR: Invalid $name source." >&2
    rm -rf "$tmp"
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "$name: ready."
}

mode="both"
with_icefall=0
for arg in "$@"; do
  case "$arg" in
    --asr-only) mode="asr" ;;
    --tts-only) mode="tts" ;;
    --with-icefall) with_icefall=1 ;;
    --help|-h)
      echo "Usage: bash setup.sh [--asr-only | --tts-only] [--with-icefall]"
      exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done
mkdir -p deps
command -v git >/dev/null 2>&1 || { echo "Install git before setup." >&2; exit 1; }
if [[ "$mode" != "tts" ]]; then
  fetch_source VietASR https://github.com/NamCyan/VietASR.git "$NAM_REF" infer/inference.py
fi
if [[ "$mode" != "asr" ]]; then
  fetch_source ZipVoice https://github.com/k2-fsa/ZipVoice.git "$ZIPVOICE_REF" zipvoice/bin/infer_zipvoice.py
fi
if [[ "$with_icefall" == 1 ]]; then
  fetch_source icefall https://github.com/k2-fsa/icefall.git "$ICEFALL_REF" egs/librispeech/ASR/zipformer/train.py
fi
echo "VietSpeech dependencies are ready."
