#!/usr/bin/env bash
# Install the ZipVoice source revision configured for VietTTS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

UPSTREAM_DIR="$PWD/zipvoice_upstream"
UPSTREAM_REF="2f7326fbfe999a3ad179e3f1af82a424d4a62819"

if [[ -f "$UPSTREAM_DIR/zipvoice/bin/train_zipvoice.py" ]]; then
  if [[ -d "$UPSTREAM_DIR/.git" ]]; then
    current_ref=$(git -C "$UPSTREAM_DIR" rev-parse HEAD)
    if [[ "$current_ref" != "$UPSTREAM_REF" ]]; then
      echo "ERROR: ZipVoice source version differs from the pinned version." >&2
      echo "Expected: $UPSTREAM_REF" >&2
      echo "Found:    $current_ref" >&2
      exit 1
    fi
  fi
  echo "VietTTS: ZipVoice dependency is already installed."
  exit 0
fi

if [[ -e "$UPSTREAM_DIR" ]]; then
  echo "ERROR: $UPSTREAM_DIR exists but is missing the ZipVoice trainer." >&2
  echo "Please inspect that directory before running setup again." >&2
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is needed to install the pinned ZipVoice framework." >&2
  exit 1
fi

# Fetch the exact audited version; keep partially downloaded files out of the project.
tmp_dir=$(mktemp -d "$PWD/.viettts-upstream.XXXXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT
mkdir -p "$tmp_dir/source"

echo "VietTTS: setting up the ZipVoice framework (one time)..."
git -C "$tmp_dir/source" init --quiet
git -C "$tmp_dir/source" remote add origin https://github.com/k2-fsa/ZipVoice.git
git -C "$tmp_dir/source" fetch --quiet --depth 1 origin "$UPSTREAM_REF"
git -C "$tmp_dir/source" checkout --quiet --detach FETCH_HEAD

if [[ ! -f "$tmp_dir/source/zipvoice/bin/train_zipvoice.py" ]]; then
  echo "ERROR: downloaded ZipVoice source is missing the trainer." >&2
  exit 1
fi
actual_ref=$(git -C "$tmp_dir/source" rev-parse HEAD)
if [[ "$actual_ref" != "$UPSTREAM_REF" ]]; then
  echo "ERROR: the retrieved ZipVoice source does not match the pinned version." >&2
  exit 1
fi
mv "$tmp_dir/source" "$UPSTREAM_DIR"
echo "VietTTS: ZipVoice is ready."
