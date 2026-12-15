"""Synthesize Vietnamese speech from a checkpoint and inspect the resulting WAV."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, run, upstream_env


def choose_checkpoint(folder: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() else folder / p
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    for pattern in ("iter-*-avg-*.pt", "best-valid-loss.pt", "checkpoint-*.pt", "epoch-*.pt"):
        found = list(folder.glob(pattern))
        if found:
            def order(item: Path):
                m = re.search(r"(?:iter|checkpoint|epoch)-(\d+)", item.name)
                return int(m.group(1)) if m else 0
            return max(found, key=order)
    raise FileNotFoundError(f"Không tìm thấy checkpoint .pt trong {folder}")


def build_command(model_dir: Path, checkpoint: Path, prompt_wav: Path, prompt_text: str,
                  text: str, output: Path, steps: int) -> list[str]:
    for p in (model_dir / "model.json", model_dir / "tokens.txt", checkpoint, prompt_wav):
        if not p.is_file():
            raise FileNotFoundError(p)
    if not prompt_text.strip() or not text.strip():
        raise ValueError("Prompt text and generation text are required")
    if steps < 1:
        raise ValueError("--num-step phải >= 1")
    return [
        sys.executable, "-m", "zipvoice.bin.infer_zipvoice",
        "--model-name", "zipvoice", "--model-dir", str(model_dir),
        "--checkpoint-name", checkpoint.name,
        "--tokenizer", "espeak", "--lang", "vi",
        "--prompt-wav", str(prompt_wav), "--prompt-text", prompt_text,
        "--text", text, "--res-wav-path", str(output),
        "--num-step", str(steps),
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=ROOT / "runs" / "viettts_finetune")
    p.add_argument("--checkpoint-name", default=None, help="Name of an existing checkpoint in --model-dir")
    p.add_argument("--prompt-wav", type=Path, required=True, help="Vietnamese reference speech file")
    p.add_argument("--prompt-text", required=True, help="Correct transcript for --prompt-wav")
    p.add_argument("--text", default="Xin chào. Đây là mẫu kiểm tra mô hình tổng hợp tiếng nói tiếng Việt.")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "tts_sample.wav")
    p.add_argument("--num-step", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    model_dir = a.model_dir.expanduser().resolve()
    chk = choose_checkpoint(model_dir, a.checkpoint_name)
    if chk.parent.resolve() != model_dir:
        p.error("Checkpoint must live in --model-dir for compatibility with upstream inference")
    cmd = build_command(model_dir, chk, a.prompt_wav.expanduser().resolve(), a.prompt_text,
                        a.text, a.output.expanduser().resolve(), a.num_step)
    env = upstream_env(require_source=not a.dry_run)
    if not a.dry_run:
        a.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    run(cmd, env=env, dry_run=a.dry_run)
    if a.dry_run:
        return
    import soundfile as sf
    import numpy as np
    audio, rate = sf.read(str(a.output), dtype="float32")
    if len(audio) < 1 or rate < 1000 or not np.isfinite(audio).all():
        raise RuntimeError("WAV đầu ra không hợp lệ; inference chạy nhưng không tạo được audio")
    result = {
        "model_dir": str(model_dir), "checkpoint": chk.name,
        "text": a.text, "output_wav": str(a.output.resolve()),
        "sample_rate": rate, "generated_duration_seconds": len(audio) / rate,
        "peak_absolute_amplitude": float(np.max(np.abs(audio))),
        "wall_seconds_including_startup": round(time.perf_counter() - start, 3),
        "evaluation_scope": "speech synthesis and waveform validation",
    }
    meta = a.output.with_suffix(".json")
    meta.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
