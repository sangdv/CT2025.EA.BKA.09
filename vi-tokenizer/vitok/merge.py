"""Ghép từ vựng tokenizer tiếng Việt vào tokenizer SentencePiece của mô hình nền
(LLaMA-2 và các mô hình cùng định dạng). Chỉ cần thư viện sentencepiece."""
import json
import os

from sentencepiece import sentencepiece_model_pb2 as sp_pb2


def load_proto(path: str) -> sp_pb2.ModelProto:
    m = sp_pb2.ModelProto()
    with open(path, "rb") as f:
        m.ParseFromString(f.read())
    return m


def merge_vocab(base: sp_pb2.ModelProto, extra: sp_pb2.ModelProto, score: float = 0.0) -> int:
    """Nối vào cuối `base` các token của `extra` chưa có trong `base`, giữ nguyên
    thứ tự của `extra`. Token gốc giữ nguyên chỉ số. Trả về số token được thêm."""
    existing = {p.piece for p in base.pieces}
    added = 0
    for p in extra.pieces:
        if p.piece not in existing:
            q = sp_pb2.ModelProto().SentencePiece()
            q.piece, q.score = p.piece, score
            base.pieces.append(q)
            existing.add(p.piece)
            added += 1
    return added


_SPECIAL = {name: {"content": tok, "lstrip": False, "normalized": True, "rstrip": False,
                   "single_word": False}
            for name, tok in (("bos_token", "<s>"), ("eos_token", "</s>"), ("unk_token", "<unk>"))}


def _hf_files(out_dir: str) -> None:
    """Ghi tokenizer_config.json và special_tokens_map.json cho LlamaTokenizer."""
    added = lambda k: {"__type": "AddedToken", **_SPECIAL[k]}
    config = {
        "add_bos_token": True, "add_eos_token": False, "bos_token": added("bos_token"),
        "clean_up_tokenization_spaces": False, "eos_token": added("eos_token"), "legacy": False,
        "model_max_length": 1000000000000000019884624838656, "pad_token": None,
        "sp_model_kwargs": {}, "tokenizer_class": "LlamaTokenizer", "unk_token": added("unk_token"),
    }
    for name, obj in (("tokenizer_config.json", config), ("special_tokens_map.json", _SPECIAL)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def merge(base_model: str, vi_model: str, out_dir: str, name: str = "vietnamese_llama.model") -> dict:
    """Tạo tokenizer ghép ở hai dạng: SentencePiece (out_dir/sp) và Hugging Face (out_dir/hf)."""
    base, extra = load_proto(base_model), load_proto(vi_model)
    n_base = len(base.pieces)
    n_added = merge_vocab(base, extra)
    data = base.SerializeToString()
    sp_dir, hf_dir = os.path.join(out_dir, "sp"), os.path.join(out_dir, "hf")
    for d in (sp_dir, hf_dir):
        os.makedirs(d, exist_ok=True)
    for path in (os.path.join(sp_dir, name), os.path.join(hf_dir, "tokenizer.model")):
        with open(path, "wb") as f:
            f.write(data)
    _hf_files(hf_dir)
    return {"base": n_base, "vi": len(extra.pieces), "added": n_added, "merged": len(base.pieces)}
