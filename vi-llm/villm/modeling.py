"""Nạp tokenizer và mô hình, mở rộng ma trận nhúng theo từ vựng mới, gắn LoRA."""
import logging
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaTokenizer

log = logging.getLogger(__name__)


def load_tokenizer(path: str) -> LlamaTokenizer:
    """Tokenizer SentencePiece gốc (không dùng bản "fast" để giữ đúng cách tách token)."""
    tok = LlamaTokenizer.from_pretrained(path, legacy=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, dtype: str = "bfloat16", attn: str = "sdpa", kbits: int = 16,
               skip_modules: Optional[List[str]] = None, device_map=None):
    """attn: "flash_attention_2" (GPU, cần gói flash-attn), "sdpa" hoặc "eager".
    kbits = 4 hoặc 8: nạp lượng tử hoá (QLoRA), các mô-đun skip_modules giữ nguyên độ chính xác."""
    torch_dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
    qcfg = None
    if kbits in (4, 8):
        qcfg = BitsAndBytesConfig(load_in_4bit=kbits == 4, load_in_8bit=kbits == 8,
                                  llm_int8_skip_modules=skip_modules,
                                  bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, attn_implementation=attn,
                                                quantization_config=qcfg, device_map=device_map,
                                                low_cpu_mem_usage=True)


@torch.no_grad()
def expand_vocab(model, new_size: int, init: str = "mean") -> int:
    """Tăng số hàng của ma trận nhúng và lớp đầu ra lên new_size. Hàng mới được khởi
    tạo bằng trung bình các hàng cũ (init="mean") hoặc theo mặc định của thư viện."""
    old = model.get_input_embeddings().weight.shape[0]
    if new_size <= old:
        return 0
    model.resize_token_embeddings(new_size, mean_resizing=False)
    if init == "mean":
        for w in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
            w[old:] = w[:old].mean(dim=0, keepdim=True)
    log.info("Mở rộng từ vựng %d -> %d", old, new_size)
    return new_size - old


def apply_lora(model, r: int, alpha: int, dropout: float, target_modules: List[str],
               modules_to_save: Optional[List[str]] = None, gradient_checkpointing: bool = True,
               kbits: int = 16):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    if kbits in (4, 8):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=target_modules, modules_to_save=modules_to_save, bias="none")
    return get_peft_model(model, cfg)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": train, "ratio": train / total}


def lora_trainable_formula(hidden: int, inter: int, layers: int, vocab: int, r: int,
                           kv_dim: Optional[int] = None, save_embeddings: bool = True) -> int:
    """Số tham số huấn luyện (công thức đóng) khi gắn LoRA vào 7 phép chiếu của LLaMA
    và huấn luyện toàn bộ nhúng + lớp đầu ra."""
    kv = kv_dim or hidden
    per_layer = r * ((hidden + hidden) * 2 + (hidden + kv) * 2 + (hidden + inter) * 3)
    return per_layer * layers + (2 * vocab * hidden if save_embeddings else 0)
