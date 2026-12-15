"""Tiện ích dùng chung: đọc split, giải mã audio, chuẩn hoá text khi chấm điểm, tính WER/CER."""
import io
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from prepare_data import DATA_DIR, SPLIT_DIR, normalize_text

_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _read3(n: int, full: bool) -> str:
    """Đọc số 0..999. full=True: có hàng trăm đầy đủ (vd 'không trăm linh năm')."""
    tr, ch, dv = n // 100, (n // 10) % 10, n % 10
    out = []
    if full or tr:
        out += [_DIGITS[tr], "trăm"]
    if ch == 0:
        if dv and (full or tr):
            out.append("linh")
    elif ch == 1:
        out.append("mười")
    else:
        out += [_DIGITS[ch], "mươi"]
    if dv:
        if dv == 1 and ch >= 2:
            out.append("mốt")
        elif dv == 5 and ch >= 1:
            out.append("lăm")
        elif dv == 4 and ch >= 2:
            out.append("tư")
        else:
            out.append(_DIGITS[dv])
    return " ".join(out)


def num2words_vi(n: int) -> str:
    if n == 0:
        return "không"
    units = ["", "nghìn", "triệu", "tỷ"]
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    if len(groups) > len(units):
        return " ".join(_DIGITS[int(c)] for c in str(n))
    parts = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        parts.append(_read3(g, full=i < len(groups) - 1))
        if units[i]:
            parts.append(units[i])
    return " ".join(parts)


def normalize_hyp(s: str) -> str:
    """Chuẩn hoá output mô hình về cùng dạng với nhãn OpenViSpeech (số viết bằng chữ)."""
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)  # 1.000.000 -> 1000000
    s = re.sub(r"(\d+)%", r"\1 phần trăm", s)
    s = re.sub(r"\d+", lambda m: f" {num2words_vi(int(m.group()))} " if len(m.group()) <= 12
               else " " + " ".join(_DIGITS[int(c)] for c in m.group()) + " ", s)
    return normalize_text(s)


def load_split(split: str, limit: int = 0):
    rows = [json.loads(l) for l in open(SPLIT_DIR / f"{split}.jsonl")]
    return rows[:limit] if limit else rows


def open_hf_dataset():
    from datasets import Audio, load_dataset, load_from_disk

    if DATA_DIR.exists():  # bản lưu bởi pull_data.py
        ds = load_from_disk(str(DATA_DIR))
    else:  # dùng cache Hugging Face (cùng thứ tự câu với bản lưu)
        ds = load_dataset("NamCyan/OpenViSpeech", split="train")
    return ds.cast_column("audio", Audio(decode=False))


def decode_audio(b: bytes, sr_out: int = 16000) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != sr_out:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_out)
    return wav


_TONE_NEW2OLD = {}
for _base, _marks_v1, _marks_v0 in (("oa", "àáảãạ", "òóỏõọ"), ("oe", "èéẻẽẹ", "òóỏõọ"), ("uy", "ỳýỷỹỵ", "ùúủũụ")):
    for _m1, _m0 in zip(_marks_v1, _marks_v0):
        _TONE_NEW2OLD[_base[0] + _m1] = _m0 + _base[1]  # "oà" -> "òa"
_TONE_RE = re.compile(r"(?<![q])(" + "|".join(_TONE_NEW2OLD) + r")\b")


def canon_tone(s: str) -> str:
    """Đưa vị trí dấu thanh về kiểu cũ (hoà -> hòa, thuý -> thúy) như đa số nhãn OpenViSpeech.
    Chỉ dùng khi chấm điểm, áp dụng cho cả ref và hyp của mọi mô hình."""
    return _TONE_RE.sub(lambda m: _TONE_NEW2OLD[m.group(1)], s)


def wer_cer(refs, hyps):
    import jiwer

    refs = [canon_tone(r) for r in refs]
    hyps = [canon_tone(h) or "<empty>" for h in hyps]
    w = jiwer.wer(refs, hyps)
    c = jiwer.cer(refs, hyps)
    return 100 * w, 100 * c


def save_results(name: str, refs, hyps, ids, extra=None):
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    w, c = wer_cer(refs, hyps)
    with open(out / f"{name}.hyp.tsv", "w") as f:
        f.write("id\tref\thyp\n")
        for i, r, h in zip(ids, refs, hyps):
            f.write(f"{i}\t{r}\t{h}\n")
    summary = {"name": name, "n": len(refs), "wer": round(w, 2), "cer": round(c, 2), **(extra or {})}
    json.dump(summary, open(out / f"{name}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    return summary
