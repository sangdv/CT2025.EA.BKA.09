"""Tạo và làm sạch dữ liệu chỉ dẫn cho SFT: chuyển cặp câu song ngữ thành chỉ dẫn
dịch máy, làm sạch dữ liệu kiểu Alpaca, lọc theo độ dài, tách tập kiểm định."""
import json
import random
import re
from typing import Dict, Iterable, List

_ZW = re.compile(r"[​‌‍﻿]+")

MT_TEMPLATES = {
    "en": ["Dịch đoạn sau sang tiếng Việt.",
           "Translate the following sentences into Vietnamese.",
           "Translate the following sentences from English to Vietnamese.",
           "Hãy dịch câu tiếng Anh sau sang tiếng Việt."],
    "vi": ["Dịch đoạn sau sang tiếng Anh.",
           "Translate the following sentences into English.",
           "Translate the following sentences from Vietnamese to English.",
           "Hãy dịch câu tiếng Việt sau sang tiếng Anh."],
}


def read_json_any(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        return json.load(f) if head == "[" else [json.loads(l) for l in f if l.strip()]


def write_jsonl(records: Iterable[Dict], path: str) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def mt_pairs_to_instructions(pairs: Iterable[Dict], seed: int = 73) -> List[Dict]:
    """Mỗi cặp {"en", "vi"} sinh một chỉ dẫn dịch theo chiều và mẫu câu ngẫu nhiên."""
    rng = random.Random(seed)
    out = []
    for p in pairs:
        src = rng.choice(["en", "vi"])
        tgt = "vi" if src == "en" else "en"
        out.append({"instruction": rng.choice(MT_TEMPLATES[src]), "input": p[src], "output": p[tgt]})
    return out


def read_parallel(en_file: str, vi_file: str) -> List[Dict]:
    with open(en_file, encoding="utf-8") as fe, open(vi_file, encoding="utf-8") as fv:
        return [{"en": e.strip(), "vi": v.strip()} for e, v in zip(fe, fv) if e.strip() and v.strip()]


def clean_alpaca(records: Iterable[Dict], drop_translation: bool = True) -> List[Dict]:
    """Bỏ ký tự độ rộng 0, khoảng trắng thừa; tuỳ chọn loại các mẫu yêu cầu dịch hoặc
    viết lại câu (thường hỏng nghĩa sau khi bộ Alpaca được dịch máy sang tiếng Việt)."""
    out = []
    for r in records:
        r = {k: re.sub(r" {2,}", " ", _ZW.sub(" ", r.get(k) or "")).strip()
             for k in ("instruction", "input", "output")}
        if not r["instruction"] or not r["output"]:
            continue
        text = " ".join(r.values()).lower()
        if drop_translation and ("dịch" in text and ("tiếng" in text or "viết lại" in text)):
            continue
        out.append(r)
    return out


def filter_by_length(records: List[Dict], tokenizer, max_tokens: int) -> List[Dict]:
    """Giữ các mẫu có tổng độ dài (lời nhắc + câu trả lời) không vượt max_tokens."""
    from villm.data import encode_chat, to_messages
    return [r for r in records if len(encode_chat(tokenizer, to_messages(r), 10 ** 9)[0]) <= max_tokens]


def split_eval(records: List[Dict], n_eval: int, seed: int = 42):
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    ev = set(idx[:n_eval])
    return [r for i, r in enumerate(records) if i not in ev], [records[i] for i in sorted(ev)]
