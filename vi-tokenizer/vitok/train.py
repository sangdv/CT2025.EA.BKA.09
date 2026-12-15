"""Huấn luyện tokenizer SentencePiece BPE cho tiếng Việt."""
import dataclasses
import json
import os
from typing import List

import sentencepiece as spm


@dataclasses.dataclass
class TrainConfig:
    """Mặc định trùng với cấu hình của bản phát hành vietnamese_sp_260615_3."""
    input: List[str]
    model_prefix: str = "vietnamese_sp_260615_3"
    model_type: str = "bpe"
    vocab_size: int = 20000
    character_coverage: float = 0.9995
    byte_fallback: bool = True
    split_digits: bool = True
    allow_whitespace_only_pieces: bool = True
    normalization_rule_name: str = "identity"
    remove_extra_whitespaces: bool = True
    input_sentence_size: int = 200_000_000
    shuffle_input_sentence: bool = True
    max_sentence_length: int = 999_999_999
    num_threads: int = os.cpu_count() or 8
    unk_surface: str = r" \342\201\207 "

    @classmethod
    def from_json(cls, path: str, **override):
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.update({k: v for k, v in override.items() if v is not None})
        return cls(**cfg)


def train(cfg: TrainConfig) -> str:
    """Huấn luyện và trả về đường dẫn tệp .model; ghi kèm tệp cấu hình .json."""
    out_dir = os.path.dirname(cfg.model_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    kwargs = dataclasses.asdict(cfg)
    kwargs["input"] = list(cfg.input)
    spm.SentencePieceTrainer.Train(input_format="text", minloglevel=1, **kwargs)
    with open(cfg.model_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(cfg), f, ensure_ascii=False, indent=2)
    return cfg.model_prefix + ".model"
