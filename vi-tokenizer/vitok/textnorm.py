"""Chuẩn hoá văn bản: Unicode NFC, ký tự điều khiển, khoảng trắng, dấu câu."""
import html
import re
import unicodedata

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​-‏  ﻿]")
_SPACES = re.compile(r"[ \t  -   　]+")
_MANY_NL = re.compile(r"\n{3,}")


def nfc(text: str) -> str:
    """Đưa văn bản về dạng dựng sẵn NFC (bắt buộc trước khi mã hoá)."""
    return unicodedata.normalize("NFC", text)


def sanitize(text: str) -> str:
    """Giải mã thực thể HTML, bỏ ký tự điều khiển và ký tự độ rộng 0,
    gộp khoảng trắng trong dòng, bỏ dòng trống thừa, chuẩn hoá NFC."""
    if not text:
        return ""
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text)
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    text = _MANY_NL.sub("\n\n", "\n".join(lines)).strip()
    return nfc(text)


# Quy tắc chuẩn hoá dấu câu, chuyển từ normalize-punctuation.perl (Moses) cho
# trường hợp ngôn ngữ khác tiếng Anh. Bỏ quy tắc nối "chữ số, khoảng trắng,
# chữ số" thành dấu chấm vì làm sai nghĩa dãy số tiếng Việt.
_PUNCT_RULES = [
    (r"\(", " ("), (r"\)", ") "), (r" +", " "), (r"\) ([.!:?;,])", r")\1"),
    (r"\( ", "("), (r" \)", ")"), (r"(\d) %", r"\1%"), (r" :", ":"), (r" ;", ";"),
    (r"`", "'"), (r"''", ' " '), ("„", '"'), ("“", '"'), ("”", '"'), ("–", "-"),
    ("—", " - "), (r" +", " "), ("´", "'"), (r"([a-zA-Z])‘([a-zA-Z])", r"\1'\2"),
    (r"([a-zA-Z])’([a-zA-Z])", r"\1'\2"), ("‘", "'"), ("‚", "'"), ("’", '"'),
    (r"''", '"'), ("´´", '"'), ("…", "..."), (" « ", ' "'), ("« ", '"'), ("«", '"'),
    (" » ", '" '), (" »", '"'), ("»", '"'), (r" %", "%"), (r" \?", "?"), (r" !", "!"),
    (r" +", " "), (r',"', '",'), (r'(\.+)"(\s*[^<])', r'"\1\2'),
]
_PUNCT_RULES = [(re.compile(p), r) for p, r in _PUNCT_RULES]


def normalize_punctuation(text: str) -> str:
    """Thống nhất các biến thể dấu nháy, gạch nối, dấu ba chấm, khoảng trắng quanh dấu câu."""
    out = []
    for line in text.split("\n"):
        for pat, rep in _PUNCT_RULES:
            line = pat.sub(rep, line)
        out.append(line.strip())
    return "\n".join(out)
