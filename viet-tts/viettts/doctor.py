"""Inspect the runtime environment and model backend dependencies."""
from __future__ import annotations
import importlib.util
import shutil
import sys
from .common import UPSTREAM_DIR, UPSTREAM_REF


def main():
    print("Python:", sys.version.split()[0])
    print("Upstream present:", (UPSTREAM_DIR / "zipvoice" / "bin" / "train_zipvoice.py").is_file())
    print("Upstream pinned commit:", UPSTREAM_REF)
    if (UPSTREAM_DIR / ".git").exists():
        import subprocess
        proc = subprocess.run(["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
        actual = proc.stdout.strip() if proc.returncode == 0 else "unknown"
        print("Upstream checked-out commit:", actual)
        if actual != UPSTREAM_REF:
            print("WARNING: upstream checkout differs from pinned README version")
    print("Git:", shutil.which("git"))
    for package in ("torch", "torchaudio", "k2", "lhotse", "vocos", "soundfile", "scipy", "datasets", "huggingface_hub", "piper_phonemize"):
        found = importlib.util.find_spec(package) is not None
        print(f"{package:20s} {'OK' if found else 'MISSING'}")
    if importlib.util.find_spec("torch"):
        try:
            import torch
            print("Torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
            if torch.cuda.is_available():
                print("GPU:", torch.cuda.get_device_name(0))
        except Exception as exc:
            print("Torch import ERROR:", exc)


if __name__ == "__main__":
    main()
