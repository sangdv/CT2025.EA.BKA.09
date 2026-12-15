"""Làm sạch theo từng nguồn dữ liệu. Mỗi hàm nhận một bản ghi (dict) và trả về
chuỗi văn bản đã làm sạch, hoặc chuỗi rỗng nếu bản ghi cần loại bỏ."""
import re

from vitok.textnorm import sanitize

try:  # trafilatura chỉ cần cho dữ liệu có thân bài dạng HTML
    import trafilatura
except ImportError:  # pragma: no cover
    trafilatura = None

_URL = re.compile(r"https?://\S+")
_TAG = re.compile(r"<[^>]+>")


def html_to_text(raw: str) -> str:
    """Trích nội dung chính của trang HTML; nếu không có trafilatura thì bỏ thẻ."""
    if not raw:
        return ""
    if trafilatura is not None and "<" in raw:
        text = trafilatura.extract(raw)
        if text:
            return sanitize(text)
    return sanitize(_TAG.sub(" ", raw))


def _join(*parts) -> str:
    return "\n\n".join(p for p in parts if p)


def clean_news(rec: dict) -> str:
    """Tin tức: tiêu đề + tóm tắt (sapo) + thân bài; bỏ dòng cuối là chữ ký,
    hashtag hoặc liên kết."""
    title = sanitize(rec.get("title", ""))
    sapo = sanitize(rec.get("sapo", ""))
    body = html_to_text(rec.get("body", ""))
    if body:
        head, _, last = body.rpartition("\n")
        if head and (len(last.split()) < 10 or "#" in last or _URL.search(last)):
            body = head
    if not (sapo or body):
        return ""
    return _join(title, sapo, body)


_WIKI_BOILERPLATE = [
    "Đây là một đổi hướng từ một trang đó đã được . Trang này được giữ lại dưới dạng "
    "một trang đổi hướng để tránh phá vỡ các liên kết, cả bên trong và bên ngoài, "
    "có thể đã được liên kết tới tên trang cũ.",
    "\nLiên kết ngoài.", "\nChú thích.", "\nTham khảo.", "\n tại Wikimedia Commons",
]


def clean_wiki(rec: dict) -> str:
    """Wikipedia (đầu ra JSON của WikiExtractor): bỏ khối mẫu và phần bản mẫu."""
    text = rec.get("text", "")
    for s in _WIKI_BOILERPLATE:
        text = text.replace(s, "")
    cut = text.find("\n<ns>10</ns>\n")
    if cut != -1:
        text = text[:cut]
    text = sanitize(text)
    return text if len(text) > 2 else ""


def clean_book(rec: dict) -> str:
    return sanitize(rec.get("text", ""))


def clean_law(rec: dict) -> str:
    """Văn bản pháp luật: tiêu đề + nội dung."""
    return _join(sanitize(rec.get("title", "")), sanitize(rec.get("content", "")))


def clean_stock(rec: dict) -> str:
    """Tin chứng khoán: bỏ câu cuối là lời cảm ơn hoặc quá ngắn (chữ ký)."""
    title = sanitize(rec.get("title", ""))
    body = sanitize(rec.get("body", ""))
    head, sep, last = body.rpartition(".")
    if sep and ("cảm ơn" in last.lower() or len(last.split()) <= 4):
        body = head + "."
    return _join(title, body)


def clean_plain(rec: dict) -> str:
    """Văn bản thuần (CulturaX, Wikipedia tiếng Anh, PG19,...)."""
    return sanitize(rec.get("text", ""))


CLEANERS = {
    "news": clean_news, "wiki": clean_wiki, "book": clean_book,
    "law": clean_law, "stock": clean_stock, "plain": clean_plain,
}
