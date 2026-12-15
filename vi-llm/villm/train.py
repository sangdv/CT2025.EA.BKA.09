"""Ba giai đoạn huấn luyện: CPT (tiền huấn luyện tiếp tục), SFT (tinh chỉnh có giám
sát) và DPO (căn chỉnh theo ưu tiên). Mỗi giai đoạn đọc một tệp cấu hình YAML gồm
các mục model, lora, data, train (mục train là tham số của TrainingArguments)."""
import json
import logging
import os

import yaml
from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

from villm.data import SFTCollator, build_preference_dataset, build_pretrain_dataset, build_sft_dataset
from villm.modeling import apply_lora, count_parameters, expand_vocab, load_model, load_tokenizer

log = logging.getLogger(__name__)


def load_config(path: str, overrides=None) -> dict:
    """Đọc YAML; overrides dạng ["train.learning_rate=1e-4", "data.block_size=1024"]."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        sec, name = key.split(".", 1)
        cfg.setdefault(sec, {})[name] = yaml.safe_load(val)
    return cfg


def _prepare(cfg: dict):
    m, lo = cfg["model"], cfg.get("lora")
    set_seed(cfg["train"].get("seed", 42))
    tok = load_tokenizer(m["tokenizer"])
    kbits = m.get("kbits", 16)
    model = load_model(m["base"], m.get("dtype", "bfloat16"), m.get("attn", "sdpa"), kbits,
                       skip_modules=(lo or {}).get("modules_to_save"),
                       device_map={"": int(os.environ.get("LOCAL_RANK", 0))} if kbits in (4, 8) else None)
    expand_vocab(model, len(tok), m.get("init_new_embeddings", "mean"))
    gc = cfg["train"].get("gradient_checkpointing", True)
    if lo:
        model = apply_lora(model, lo["r"], lo["alpha"], lo.get("dropout", 0.05), lo["target_modules"],
                           lo.get("modules_to_save"), gc, kbits)
    elif gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log.info("Tham số: %s", count_parameters(model))
    return tok, model


def _args(cfg: dict, cls=TrainingArguments):
    t = dict(cfg["train"])
    t.pop("gradient_checkpointing", None)  # đã xử lý khi gắn LoRA
    return cls(**t)


def _finish(trainer, tok, cfg):
    out = cfg["train"]["output_dir"]
    trainer.save_model(out)  # với LoRA: adapter + embed_tokens + lm_head
    tok.save_pretrained(out)
    with open(os.path.join(out, "villm_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return out


def run_pretrain(cfg: dict) -> str:
    tok, model = _prepare(cfg)
    d = cfg["data"]
    ds = build_pretrain_dataset(tok, d["train_files"], d.get("block_size", 512), d.get("num_proc"),
                                d.get("cache_dir"))
    split = ds.train_test_split(test_size=d.get("validation_split", 0.001), seed=cfg["train"].get("seed", 42))
    args = _args(cfg)
    trainer = Trainer(model=model, args=args, train_dataset=split["train"],
                      eval_dataset=split["test"] if args.eval_strategy != "no" else None,
                      data_collator=default_data_collator, processing_class=tok)
    trainer.train(resume_from_checkpoint=cfg["train"].get("resume_from_checkpoint"))
    return _finish(trainer, tok, cfg)


def run_sft(cfg: dict) -> str:
    tok, model = _prepare(cfg)
    d = cfg["data"]
    system = d.get("system_prompt")
    kw = {"system": system} if system else {}
    train = build_sft_dataset(tok, d["train_files"], d.get("max_seq_length", 512), d.get("num_proc"), **kw)
    evald = build_sft_dataset(tok, d["eval_files"], d.get("max_seq_length", 512), **kw) if d.get("eval_files") else None
    trainer = Trainer(model=model, args=_args(cfg), train_dataset=train, eval_dataset=evald,
                      data_collator=SFTCollator(tok.pad_token_id), processing_class=tok)
    trainer.train(resume_from_checkpoint=cfg["train"].get("resume_from_checkpoint"))
    return _finish(trainer, tok, cfg)


def run_dpo(cfg: dict) -> str:
    """Căn chỉnh theo ưu tiên bằng DPO (thư viện TRL). Mô hình xuất phát là mô hình SFT
    đã gộp trọng số; với LoRA, mô hình tham chiếu là chính nó khi tắt adapter."""
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer
    m, lo, d = cfg["model"], cfg.get("lora"), cfg["data"]
    set_seed(cfg["train"].get("seed", 42))
    tok = load_tokenizer(m["tokenizer"])
    model = load_model(m["base"], m.get("dtype", "bfloat16"), m.get("attn", "sdpa"))
    expand_vocab(model, len(tok))
    peft_cfg = None
    if lo:
        peft_cfg = LoraConfig(task_type="CAUSAL_LM", r=lo["r"], lora_alpha=lo["alpha"],
                              lora_dropout=lo.get("dropout", 0.05), target_modules=lo["target_modules"])
    system = d.get("system_prompt")
    train = build_preference_dataset(d["train_files"], **({"system": system} if system else {}))
    evald = build_preference_dataset(d["eval_files"]) if d.get("eval_files") else None
    t = dict(cfg["train"])
    t.setdefault("max_length", d.get("max_seq_length", 1024))
    t.setdefault("max_prompt_length", d.get("max_prompt_length", 512))
    args = DPOConfig(**t)
    trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=train, eval_dataset=evald,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    return _finish(trainer, tok, cfg)
