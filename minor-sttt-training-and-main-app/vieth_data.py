"""ViEthSpeech: audio tiếng dân tộc (H'Mông / Ba Na / Ê Đê) -> văn bản tiếng Việt (speech translation).

Dùng chung cho whisper_train/ và seamless_train/:
    from vieth_data import load_split, clean_text, LANGS
    ds = load_split("train")            # gộp 3 ngôn ngữ: cột audio, text, duration
    ds = load_split("test", langs=["ede"])

Chỉ số các split nằm ở data/vieth_splits/{train,validation,test}.json (tạo bởi prepare_vieth.py).
Không copy dữ liệu: chọn dòng bằng .select() trên bản gốc đã giải nén.
"""
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ViEthSpeech"
SPLIT_DIR = ROOT / "data" / "vieth_splits"
LANGS = ["hmn", "bana", "ede"]
LANG_NAMES = {"hmn": "H'Mông", "bana": "Ba Na", "ede": "Ê Đê"}


def clean_text(s: str) -> str:
    """Chuẩn hoá nhẹ nhãn tiếng Việt: NFC, chữ thường, bỏ khoảng trắng trước dấu câu, gộp khoảng trắng.
    Giữ dấu câu và chữ số (đây là bản dịch, không phải phiên âm)."""
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_lang(lang: str):
    from datasets import load_from_disk

    return load_from_disk(str(DATA_DIR / lang))


def load_split(split: str, langs=None, limit_per_lang: int = 0):
    """Trả về datasets.Dataset gộp các ngôn ngữ (cột audio, text, duration).
    Không thêm cột 'lang': add_column buộc datasets copy toàn bộ audio. Muốn tách theo ngôn ngữ thì
    gọi load_split(split, langs=[lang])."""
    from datasets import concatenate_datasets

    idx = json.load(open(SPLIT_DIR / f"{split}.json"))
    parts = []
    for lang in langs or LANGS:
        rows = idx[lang][:limit_per_lang] if limit_per_lang else idx[lang]
        parts.append(_load_lang(lang).select(rows))
    return concatenate_datasets(parts) if len(parts) > 1 else parts[0]
