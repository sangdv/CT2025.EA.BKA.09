"""Gộp trọng số LoRA (kèm nhúng và lớp đầu ra đã huấn luyện) vào mô hình nền và lưu
mô hình hoàn chỉnh ở định dạng Hugging Face (safetensors)."""
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from villm.modeling import expand_vocab, load_tokenizer


def merge_lora(base: str, adapter: str, output: str, dtype: str = "bfloat16",
               max_shard_size: str = "2GB") -> dict:
    tok = load_tokenizer(adapter if os.path.exists(os.path.join(adapter, "tokenizer.model")) else base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=getattr(torch, dtype), low_cpu_mem_usage=True)
    expand_vocab(model, len(tok), init="mean")  # kích thước phải khớp lúc huấn luyện
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.config.vocab_size = len(tok)
    model.save_pretrained(output, safe_serialization=True, max_shard_size=max_shard_size)
    tok.save_pretrained(output)
    n = sum(p.numel() for p in model.parameters())
    return {"output": output, "parameters": n, "vocab": len(tok)}
