"""Dòng lệnh: dịch một hoặc nhiều file audio sang văn bản tiếng Việt, xuất .txt và .srt.

    python app/cli.py audio1.wav audio2.mp3 --model "PhoWhisper-medium (khuyến nghị)" --out out_dir
    python app/cli.py --list-models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_engine import DecodeOptions, ModelManager, load_audio, model_catalog, transcribe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="*")
    ap.add_argument("--model", default=next(iter(model_catalog())))
    ap.add_argument("--out", default="outputs_app")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--max-len", type=float, default=20.0)
    ap.add_argument("--no-vad", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    a = ap.parse_args()
    if a.list_models or not a.audio:
        for k, v in model_catalog().items():
            print(f"{k:35s} [{v['kind']}] {v['path']}")
        return
    mgr = ModelManager(device=a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    opt = DecodeOptions(num_beams=a.beams)
    for p in a.audio:
        res = transcribe(mgr, a.model, load_audio(p), opt, max_len=a.max_len, use_silero=not a.no_vad)
        stem = Path(p).stem
        (out / f"{stem}.txt").write_text(res.text + "\n", encoding="utf-8")
        (out / f"{stem}.srt").write_text(res.srt, encoding="utf-8")
        print(f"[{stem}] {res.audio_sec:.1f}s audio, {len(res.segments)} đoạn, RTF {res.rtf:.3f}")
        print(res.text)


if __name__ == "__main__":
    main()
