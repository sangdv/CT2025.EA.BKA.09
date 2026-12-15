"""Đọc dữ liệu thô nhiều định dạng, làm sạch theo nguồn và xuất văn bản thuần."""
import glob
import json
import logging
import os
import random
from typing import Dict, Iterator

from vitok.cleaners import CLEANERS
from vitok.textnorm import normalize_punctuation

log = logging.getLogger(__name__)


def iter_records(pattern: str) -> Iterator[Dict]:
    """Duyệt bản ghi từ các tệp .jsonl, .json (mảng), .parquet hoặc .txt (mỗi dòng
    là một văn bản). `pattern` có thể chứa ký tự đại diện."""
    files = sorted(glob.glob(pattern)) or [pattern]
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".jsonl":
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        elif ext == ".json":
            try:
                import ijson  # đọc luồng tệp JSON rất lớn
                with open(path, "rb") as f:
                    yield from ijson.items(f, "item")
            except ImportError:
                with open(path, encoding="utf-8") as f:
                    yield from json.load(f)
        elif ext == ".parquet":
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000):
                yield from batch.to_pylist()
        else:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield {"text": line.rstrip("\n")}


def clean_source(name: str, pattern: str, kind: str, out_path: str,
                 punct: bool = False, sample_files: int = 0, seed: int = 73) -> Dict:
    """Làm sạch một nguồn và ghi ra JSONL {"source", "text"}.

    kind: news | wiki | book | law | stock | plain (xem vitok.cleaners).
    punct: áp dụng chuẩn hoá dấu câu kiểu Moses.
    sample_files: nếu > 0, chỉ lấy ngẫu nhiên số tệp này (ví dụ CulturaX).
    """
    cleaner = CLEANERS[kind]
    if sample_files:
        files = sorted(glob.glob(pattern))
        random.Random(seed).shuffle(files)
        patterns = files[:sample_files]
    else:
        patterns = [pattern]
    n_in = n_out = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        for pat in patterns:
            for rec in iter_records(pat):
                n_in += 1
                text = cleaner(rec)
                if punct and text:
                    text = normalize_punctuation(text)
                if text:
                    fo.write(json.dumps({"source": name, "text": text}, ensure_ascii=False) + "\n")
                    n_out += 1
    log.info("%s: %d bản ghi đọc, %d bản ghi giữ lại", name, n_in, n_out)
    return {"source": name, "read": n_in, "kept": n_out}


def export_txt(jsonl_paths, out_txt: str, one_line_per_doc: bool = False) -> int:
    """Gộp các tệp JSONL đã làm sạch thành một tệp văn bản làm đầu vào huấn luyện
    tokenizer. Mặc định giữ nguyên xuống dòng bên trong văn bản (mỗi đoạn một dòng);
    one_line_per_doc=True ghép cả văn bản thành một dòng."""
    n = 0
    with open(out_txt, "w", encoding="utf-8") as fo:
        for p in jsonl_paths:
            for rec in iter_records(p):
                text = rec["text"].strip()
                if one_line_per_doc:
                    text = " ".join(text.split("\n"))
                if text:
                    fo.write(text + "\n")
                    n += 1
    return n
