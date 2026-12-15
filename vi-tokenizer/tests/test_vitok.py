"""Kiểm thử: python -m pytest -q tests"""
import hashlib
import json
import os
import unicodedata

import pytest
import sentencepiece as spm

from vitok.cleaners import clean_news, clean_stock, clean_wiki
from vitok.corpus import clean_source, export_txt
from vitok.dedup import dedup_files
from vitok.evaluate import SPTokenizer, evaluate
from vitok.merge import load_proto, merge
from vitok.textnorm import normalize_punctuation, sanitize
from vitok.train import TrainConfig, train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE = os.path.join(ROOT, "pretrained", "vietnamese_sp_260615_3.model")
MERGED = os.path.join(ROOT, "pretrained", "vi_llama_260615_3", "sp", "vietnamese_llama.model")
BASE = os.environ.get("LLAMA2_TOKENIZER", os.path.join(ROOT, "pretrained", "llama2", "tokenizer.model"))
SENTS = [
    "Đại học Bách khoa Hà Nội triển khai mô hình ngôn ngữ lớn trên thiết bị biên.",
    "Nghị định số 63/2010/NĐ-CP ngày 08 tháng 6 năm 2010 của Chính phủ.",
    "Giá vàng tăng 2,5% lên 85.600.000 đồng/lượng 😀",
    "def f(x):\n\treturn x**2  # chú thích",
]


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def test_sanitize_nfc():
    raw = unicodedata.normalize("NFD", "Tiếng&nbsp;Việt​  có   dấu")
    assert sanitize(raw) == "Tiếng Việt có dấu"
    assert unicodedata.is_normalized("NFC", sanitize(raw))


def test_punctuation():
    assert normalize_punctuation("“Xin chào” – bạn …") == '"Xin chào" - bạn ...'


def test_cleaners():
    rec = {"title": "Tiêu đề", "sapo": "Tóm tắt.", "body": "<p>Thân bài dài đủ để giữ lại trong kết quả.</p>"}
    assert clean_news(rec).startswith("Tiêu đề\n\nTóm tắt.")
    assert clean_wiki({"text": "Nội dung.\nTham khảo."}) == "Nội dung."
    assert clean_stock({"title": "T", "body": "Cổ phiếu tăng mạnh. Xin cảm ơn"}).endswith("tăng mạnh.")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    base = [f"Văn bản số {i}: mô hình ngôn ngữ tiếng Việt được huấn luyện trên dữ liệu "
            f"tin tức, sách và văn bản pháp luật, phiên bản thử nghiệm thứ {i}." for i in range(300)]
    raw = d / "raw.jsonl"
    with open(raw, "w", encoding="utf-8") as f:
        for t in base + base[:50]:          # 50 bản trùng lặp
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    clean_source("plain", str(raw), "plain", str(d / "clean.jsonl"))
    stats = dedup_files([str(d / "clean.jsonl")], str(d / "dedup.jsonl"))
    export_txt([str(d / "dedup.jsonl")], str(d / "train.txt"))
    return d, stats


def test_dedup(corpus):
    _, stats = corpus
    assert stats["duplicates"] >= 50 and stats["kept"] <= 300


def test_train_deterministic(corpus):
    d, _ = corpus
    outs = []
    for k in range(2):
        cfg = TrainConfig(input=[str(d / "train.txt")], model_prefix=str(d / f"m{k}"),
                          vocab_size=400, num_threads=1)
        outs.append([(x.piece, x.score) for x in load_proto(train(cfg)).pieces])
    assert outs[0] == outs[1]  # cùng dữ liệu, cùng cấu hình cho cùng bộ từ vựng
    sp = spm.SentencePieceProcessor(model_file=str(d / "m0.model"))
    assert sp.get_piece_size() == 400 and all(sp.decode(sp.encode(s)) == s for s in SENTS[:3])


@pytest.mark.skipif(not os.path.exists(RELEASE), reason="thiếu tokenizer phát hành")
def test_release_tokenizer():
    tok = SPTokenizer(RELEASE)
    assert tok.pieces(SENTS[0])[:4] == ["▁Đại", "▁học", "▁Bách", "▁khoa"]
    r = evaluate(tok, SENTS[:3])
    assert r["unk"] == 0 and r["roundtrip_pct"] == 100.0


@pytest.mark.skipif(not os.path.exists(BASE), reason="cần tokenizer.model của LLaMA-2 (LLAMA2_TOKENIZER)")
def test_merge_reproduces_release(tmp_path):
    stats = merge(BASE, RELEASE, str(tmp_path))
    assert stats == {"base": 32000, "vi": 20000, "added": 13449, "merged": 45449}
    assert md5(tmp_path / "sp" / "vietnamese_llama.model") == md5(MERGED)


@pytest.mark.skipif(not os.path.exists(MERGED), reason="thiếu tokenizer ghép")
def test_merged_lossless():
    tok = SPTokenizer(MERGED)
    assert len(load_proto(MERGED).pieces) == 45449
    assert all(tok.decode(tok.ids(s)) == s for s in SENTS)
