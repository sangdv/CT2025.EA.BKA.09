"""Khử trùng lặp gần đúng bằng MinHash và băm nhạy cục bộ (LSH).

Mỗi văn bản được biểu diễn bằng tập n-gram từ (mặc định 5-gram, chữ thường);
hai văn bản có độ tương đồng Jaccard ước lượng >= threshold được coi là trùng,
chỉ văn bản xuất hiện trước được giữ lại. Xử lý tuần tự nên có thể chạy lần lượt
trên nhiều nguồn với cùng một chỉ mục LSH (khử trùng lặp trong và giữa các nguồn).
"""
import json
import logging
import re

from datasketch import MinHash, MinHashLSH

from vitok.corpus import iter_records

log = logging.getLogger(__name__)
_WORD = re.compile(r"\w+", re.UNICODE)


def shingles(text: str, n: int = 5):
    toks = _WORD.findall(text.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


class NearDedup:
    def __init__(self, threshold: float = 0.8, num_perm: int = 256, ngram: int = 5, seed: int = 73):
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.num_perm, self.ngram, self.seed = num_perm, ngram, seed
        self.n_seen = 0

    def signature(self, text: str) -> MinHash:
        m = MinHash(num_perm=self.num_perm, seed=self.seed)
        m.update_batch(s.encode("utf-8") for s in shingles(text, self.ngram))
        return m

    def is_duplicate(self, text: str) -> bool:
        """Trả về True nếu văn bản trùng với văn bản đã gặp; ngược lại ghi nhận nó."""
        m = self.signature(text)
        if self.lsh.query(m):
            return True
        self.lsh.insert(f"d{self.n_seen}", m)
        self.n_seen += 1
        return False


def dedup_files(in_paths, out_path: str, threshold: float = 0.8, num_perm: int = 256,
                ngram: int = 5, seed: int = 73) -> dict:
    """Khử trùng lặp các tệp JSONL (theo thứ tự đưa vào) và ghi kết quả ra out_path."""
    dd = NearDedup(threshold, num_perm, ngram, seed)
    n_in = n_dup = 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for p in in_paths:
            for rec in iter_records(p):
                n_in += 1
                if dd.is_duplicate(rec["text"]):
                    n_dup += 1
                    continue
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("Khử trùng lặp: %d văn bản, loại %d (%.2f%%)", n_in, n_dup, 100 * n_dup / max(n_in, 1))
    return {"read": n_in, "duplicates": n_dup, "kept": n_in - n_dup}
