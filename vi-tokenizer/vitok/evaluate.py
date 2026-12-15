"""Đánh giá tokenizer: số token trên một từ chính tả, ký tự trên token, tỉ lệ âm
tiết một token, tỉ lệ token byte, UNK, giải mã không mất mát, độ nhạy NFD."""
import re
import unicodedata
from typing import Dict, List

import sentencepiece as spm

_SYLLABLE = re.compile(r"[^\W\d_]+")
_BYTE = re.compile(r"^<0x[0-9A-F]{2}>$")


class SPTokenizer:
    def __init__(self, path: str):
        self.sp = spm.SentencePieceProcessor(model_file=path)

    def pieces(self, text: str) -> List[str]:
        return self.sp.encode(text, out_type=str)

    def ids(self, text: str) -> List[int]:
        return self.sp.encode(text)

    def decode(self, ids: List[int]) -> str:
        return self.sp.decode(ids)

    def piece_bytes(self, piece: str) -> bytes:
        if _BYTE.match(piece):
            return bytes([int(piece[3:5], 16)])
        return piece.replace("▁", " ").encode("utf-8")


def _spans(tok: SPTokenizer, text: str):
    """Khoảng byte [đầu, cuối) của từng token trên văn bản gốc."""
    pieces = tok.pieces(text)
    chunks = [tok.piece_bytes(p) for p in pieces]
    joined, raw = b"".join(chunks), text.encode("utf-8")
    pos = -1 if joined == b" " + raw else 0  # tiền tố khoảng trắng giả của SentencePiece
    if joined not in (raw, b" " + raw):
        return pieces, None
    spans = []
    for c in chunks:
        spans.append((max(pos, 0), pos + len(c)))
        pos += len(c)
    return pieces, spans


def evaluate(tok: SPTokenizer, lines: List[str], baseline_tokens: int = 0) -> Dict:
    n_tok = n_byte = n_unk = n_rt = syl = syl1 = 0
    n_words = sum(len(l.split()) for l in lines)
    n_chars = sum(len(l) for l in lines)
    for line in lines:
        ids = tok.ids(line)
        n_tok += len(ids)
        n_unk += sum(1 for i in ids if tok.sp.is_unknown(i))
        n_byte += sum(1 for i in ids if tok.sp.is_byte(i))
        n_rt += tok.decode(ids) == line
        _, spans = _spans(tok, line)
        if spans is None:
            continue
        for m in _SYLLABLE.finditer(line):
            b0 = len(line[:m.start()].encode("utf-8"))
            b1 = b0 + len(m.group().encode("utf-8"))
            syl += 1
            syl1 += sum(1 for a, b in spans if a < b1 and b > b0) == 1
    nfd_tok = sum(len(tok.ids(unicodedata.normalize("NFD", l))) for l in lines)
    res = {
        "lines": len(lines), "words": n_words, "tokens": n_tok,
        "fertility": n_tok / n_words, "chars_per_token": n_chars / n_tok,
        "single_token_syllable_pct": 100 * syl1 / max(syl, 1),
        "byte_token_pct": 100 * n_byte / n_tok, "unk": n_unk,
        "roundtrip_pct": 100 * n_rt / len(lines), "fertility_nfd": nfd_tok / n_words,
    }
    if baseline_tokens:
        res["relative_length_pct"] = 100 * n_tok / baseline_tokens
    return res


def read_lines(path: str, nfc: bool = True) -> List[str]:
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    return [unicodedata.normalize("NFC", l) for l in lines] if nfc else lines
