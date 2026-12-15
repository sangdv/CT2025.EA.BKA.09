"""Đánh giá (Pho)Whisper trên split test/dev của OpenViSpeech.

Ví dụ:
  python whisper_eval.py --model vinai/PhoWhisper-small --name phowhisper-small_zeroshot
  python whisper_eval.py --model exp/phowhisper-small-ft --name phowhisper-small_ft
"""
import argparse
import time

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asr_common import decode_audio, load_split, normalize_hyp, open_hf_dataset, save_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ds = open_hf_dataset()
    rows = load_split(a.split, a.limit)

    refs, hyps_raw, ids = [], [], []
    t0 = time.time()
    audio_sec = 0.0
    for s in range(0, len(rows), a.batch_size):
        batch = rows[s:s + a.batch_size]
        wavs = [decode_audio(ds[r["idx"]]["audio"]["bytes"]) for r in batch]
        audio_sec += sum(len(w) for w in wavs) / 16000
        feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            out = model.generate(feats.cuda().to(torch.bfloat16), language="vi", task="transcribe",
                                 num_beams=a.num_beams, max_new_tokens=225)
        hyps_raw += proc.batch_decode(out, skip_special_tokens=True)
        refs += [r["text"] for r in batch]
        ids += [r["idx"] for r in batch]
        print(f"{len(refs)}/{len(rows)}", flush=True)
    elapsed = time.time() - t0
    hyps = [normalize_hyp(h) for h in hyps_raw]
    save_results(a.name, refs, hyps, ids, extra={
        "model": a.model, "split": a.split, "num_beams": a.num_beams,
        "rtf": round(elapsed / audio_sec, 4),
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    })


if __name__ == "__main__":
    main()
