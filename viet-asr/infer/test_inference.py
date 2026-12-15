"""Kiểm tra mã suy luận với checkpoint đã train, trên split dev/test của OpenViSpeech.

1. Offline: nhận dạng từng câu theo batch, tính WER/CER (so với kết quả decode.py của icefall).
2. Streaming: ghép liên tiếp các câu của từng tập podcast thành audio dài, đẩy vào
   StreamingRecognizer theo chunk 320 ms; so WER streaming với WER offline trên cùng các câu.

  python infer/test_inference.py --model models/zipformer-vi
  python infer/test_inference.py --model models/zipformer-vi --stream-minutes 30 --limit 0
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # asr_common, prepare_data
from asr_common import decode_audio, load_split, normalize_hyp, open_hf_dataset, wer_cer
from inference import SR, StreamConfig, StreamingRecognizer, load_model
from prepare_data import POOLED


def offline(asr, ds, rows, decoding, bs):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])  # gom câu cùng độ dài
    hyps, audio, t_total = [""] * len(rows), 0.0, 0.0
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        wavs = [decode_audio(ds[rows[i]["idx"]]["audio"]["bytes"]) for i in idx]
        audio += sum(len(w) for w in wavs) / SR
        t = time.perf_counter()
        out = asr.transcribe_batch(wavs, decoding)
        t_total += time.perf_counter() - t
        for i, h in zip(idx, out):
            hyps[i] = normalize_hyp(h)
    return hyps, t_total / audio


def streaming(asr, ds, rows, minutes, chunk, cfg):
    eps = {}
    for i, r in enumerate(rows):
        if r["src"] not in POOLED:
            eps.setdefault(r["src"], []).append(i)
    refs, hyps, used, audio, compute, n_part, n_final, final_ms = [], [], [], 0.0, 0.0, 0, 0, []
    for src in sorted(eps):
        if audio >= minutes * 60:
            break
        idx = sorted(eps[src], key=lambda i: rows[i]["idx"])
        wav = np.concatenate([decode_audio(ds[rows[i]["idx"]]["audio"]["bytes"]) for i in idx])
        s = StreamingRecognizer(asr, cfg)
        step = int(chunk * SR)
        t = time.perf_counter()
        for k in range(0, len(wav), step):
            for ev in s.accept(wav[k:k + step]):
                n_part += ev.kind == "partial"
                if ev.kind == "final":
                    n_final += 1
                    final_ms.append(ev.compute_ms)
        s.flush()
        compute += time.perf_counter() - t
        audio += len(wav) / SR
        refs.append(" ".join(rows[i]["text"] for i in idx))
        hyps.append(normalize_hyp(" ".join(x.text for x in s.finals)))
        used += idx
        print(f"  {src}: {len(idx)} câu, {len(wav) / SR / 60:.1f} phút, {len(s.finals)} đoạn", flush=True)
    return refs, hyps, used, dict(audio_min=audio / 60, rtf=compute / audio, partials=n_part, finals=n_final,
                                  final_ms=float(np.median(final_ms)) if final_ms else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0, help="số câu cho phần offline (0 = tất cả)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--decoding", default="greedy_search,modified_beam_search")
    p.add_argument("--stream-minutes", type=float, default=20, help="0 = bỏ qua phần streaming")
    p.add_argument("--chunk", type=float, default=0.32)
    a = p.parse_args()

    asr = load_model(a.model, a.device)
    ds = open_hf_dataset()
    rows = load_split(a.split)
    print(f"Mô hình {asr.name}: {asr.num_params / 1e6:.1f}M tham số, split {a.split}: {len(rows)} câu")

    off_rows = rows[:a.limit] if a.limit else rows
    refs = [r["text"] for r in off_rows]
    best = {}
    for dec in (a.decoding.split(",") if asr.name == "zipformer" else ["greedy"]):
        hyps, rtf = offline(asr, ds, off_rows, dec, a.batch_size)
        w, c = wer_cer(refs, hyps)
        best[dec] = hyps
        print(f"[offline] {dec:22s} WER {w:5.2f}  CER {c:5.2f}  RTF {rtf:.4f}  ({len(off_rows)} câu)")

    if a.stream_minutes > 0:
        print(f"[streaming] chunk {a.chunk * 1000:.0f} ms, các tập podcast tới ~{a.stream_minutes:.0f} phút:")
        cfg = StreamConfig()
        srefs, shyps, used, st = streaming(asr, ds, rows, a.stream_minutes, a.chunk, cfg)
        w_s, c_s = wer_cer(srefs, shyps)
        # Offline trên cùng các câu, cùng cách giải mã kết quả chốt (mặc định của mô hình)
        oh, _ = offline(asr, ds, [rows[i] for i in used], None, a.batch_size)
        w_o, c_o = wer_cer([rows[i]["text"] for i in used], oh)
        print(f"[streaming] {st['audio_min']:.1f} phút audio, {st['finals']} đoạn chốt, {st['partials']} kết quả tạm, "
              f"RTF {st['rtf']:.4f}, giải mã 1 đoạn chốt (median) {st['final_ms']:.0f} ms")
        print(f"[streaming] WER {w_s:5.2f}  CER {c_s:5.2f}   |  offline cùng câu: WER {w_o:5.2f}  CER {c_o:5.2f}")


if __name__ == "__main__":
    main()
