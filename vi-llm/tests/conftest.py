"""Dựng mô hình LLaMA tí hon (khởi tạo ngẫu nhiên, 32.000 token như LLaMA-2) để
kiểm thử toàn bộ quy trình trên CPU mà không cần tải mô hình 7B."""
import json
import os

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VI_TOK = os.path.join(ROOT, "tokenizer", "vi_llama_260615_3")

SAMPLES_TXT = [
    "Hà Nội là thủ đô của nước Cộng hoà xã hội chủ nghĩa Việt Nam.",
    "Mô hình ngôn ngữ lớn được huấn luyện trên dữ liệu văn bản tiếng Việt và tiếng Anh.",
    "Đại học Bách khoa Hà Nội đào tạo kỹ sư công nghệ thông tin.",
    "The quick brown fox jumps over the lazy dog.",
] * 40


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from sentencepiece import sentencepiece_model_pb2 as pb
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer
    d = tmp_path_factory.mktemp("tiny")
    # tokenizer LLaMA-2 gốc = 32.000 token đầu của tokenizer ghép
    m = pb.ModelProto()
    m.ParseFromString(open(os.path.join(VI_TOK, "tokenizer.model"), "rb").read())
    del m.pieces[32000:]
    base = d / "base"
    base.mkdir()
    (base / "tokenizer.model").write_bytes(m.SerializeToString())
    LlamaTokenizer(vocab_file=str(base / "tokenizer.model"), legacy=False).save_pretrained(base)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=172, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    LlamaForCausalLM(cfg).save_pretrained(base)
    data = d / "data"
    data.mkdir()
    (data / "pt.txt").write_text("\n".join(SAMPLES_TXT), encoding="utf-8")
    sft = [{"instruction": "Thủ đô của Việt Nam là gì?", "input": "", "output": "Thủ đô của Việt Nam là Hà Nội."},
           {"conversations": [{"from": "human", "value": "Xin chào"}, {"from": "gpt", "value": "Chào bạn!"},
                              {"from": "human", "value": "Bạn là ai?"}, {"from": "gpt", "value": "Tôi là trợ lý."}]},
           {"instruction": "Dịch sang tiếng Anh.", "input": "Xin cảm ơn", "output": "Thank you"}] * 8
    with open(data / "sft.jsonl", "w", encoding="utf-8") as f:
        for r in sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(data / "pref.jsonl", "w", encoding="utf-8") as f:
        for _ in range(8):
            f.write(json.dumps({"prompt": "Thủ đô của Việt Nam là gì?", "chosen": "Hà Nội.",
                                "rejected": "Tôi không biết."}, ensure_ascii=False) + "\n")
    return d


def train_section(out, **kw):
    t = dict(output_dir=str(out), max_steps=4, per_device_train_batch_size=4, learning_rate=1e-3,
             logging_steps=1, save_strategy="no", eval_strategy="no", report_to=[], seed=73,
             use_cpu=True, gradient_checkpointing=False)
    t.update(kw)
    return t
