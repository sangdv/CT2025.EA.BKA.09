"""Download ZipVoice Vietnamese model files into the inference model directory."""
import argparse
from pathlib import Path
import shutil

from viet_speech.config import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="hynt/ZipVoice-Vietnamese-2500h")
    p.add_argument("--checkpoint", default="iter-525000-avg-2.pt")
    p.add_argument("--output", type=Path, default=ROOT / "models" / "zipvoice_vi_base")
    a = p.parse_args()
    from huggingface_hub import hf_hub_download
    a.output.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokens.txt", a.checkpoint):
        target = a.output / name
        if target.is_file() and target.stat().st_size > 0:
            print("Existing:", target)
            continue
        print("Downloading:", name, flush=True)
        source = hf_hub_download(a.repo, filename=name)
        shutil.copy2(source, target)
    print("TTS model ready:", a.output.resolve())


if __name__ == "__main__":
    main()
