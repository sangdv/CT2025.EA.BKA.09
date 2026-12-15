"""Chuẩn bị dữ liệu cho ba giai đoạn: tiền huấn luyện tiếp tục (CPT), tinh chỉnh
có giám sát (SFT) và căn chỉnh theo ưu tiên (DPO)."""
import glob
import json
import logging
import os
from dataclasses import dataclass
from itertools import chain
from typing import Dict, List, Sequence

import datasets
import torch

from villm.prompts import SYSTEM_PROMPT, split_turns

log = logging.getLogger(__name__)
IGNORE_INDEX = -100


# ----------------------------------------------------------------- CPT
def _expand(paths) -> List[str]:
    out = []
    for p in ([paths] if isinstance(paths, str) else paths):
        if os.path.isdir(p) and not os.path.exists(os.path.join(p, "dataset_info.json")):
            out += sorted(glob.glob(os.path.join(p, "*.txt")) + glob.glob(os.path.join(p, "*.jsonl")))
        else:
            out += sorted(glob.glob(p)) or [p]
    return out


def load_texts(paths) -> datasets.Dataset:
    """Nạp văn bản thô: tệp .txt (mỗi dòng một văn bản), .jsonl (trường "text")
    hoặc thư mục Dataset đã lưu bằng save_to_disk."""
    parts = []
    for p in _expand(paths):
        if os.path.isdir(p):
            ds = datasets.load_from_disk(p)
        elif p.endswith(".jsonl") or p.endswith(".json"):
            ds = datasets.load_dataset("json", data_files=p, split="train")
        else:
            ds = datasets.load_dataset("text", data_files=p, split="train")
        parts.append(ds.select_columns(["text"]))
    return datasets.concatenate_datasets(parts)


def build_pretrain_dataset(tokenizer, paths, block_size: int = 512, num_proc: int = None,
                           cache_dir: str = None) -> datasets.Dataset:
    """Mã hoá văn bản (thêm <s> đầu, </s> cuối mỗi văn bản), nối liền và cắt thành
    các khối block_size token; nhãn trùng đầu vào (mô hình ngôn ngữ nhân quả)."""
    if cache_dir and os.path.exists(os.path.join(cache_dir, "dataset_info.json")):
        return datasets.load_from_disk(cache_dir)
    eos = tokenizer.eos_token_id

    def tok(batch):
        ids = tokenizer(batch["text"], add_special_tokens=True)["input_ids"]
        return {"input_ids": [x + [eos] for x in ids]}

    def group(batch):
        allids = list(chain(*batch["input_ids"]))
        n = (len(allids) // block_size) * block_size
        blocks = [allids[i:i + block_size] for i in range(0, n, block_size)]
        return {"input_ids": blocks, "labels": [b[:] for b in blocks]}

    ds = load_texts(paths)
    ds = ds.map(tok, batched=True, num_proc=num_proc, remove_columns=ds.column_names, desc="Mã hoá")
    ds = ds.map(group, batched=True, num_proc=num_proc, desc=f"Ghép khối {block_size}")
    if cache_dir:
        ds.save_to_disk(cache_dir)
    return ds


# ----------------------------------------------------------------- SFT
def to_messages(rec: Dict) -> List[Dict]:
    """Chuyển một bản ghi về danh sách tin nhắn. Hỗ trợ ba định dạng:
    Alpaca {instruction, input, output}; ShareGPT {conversations: [{from, value}]};
    OpenAI {messages: [{role, content}]}. Có thể trộn nhiều định dạng trong một tệp."""
    if rec.get("messages"):
        return rec["messages"]
    if rec.get("conversations"):
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                "system": "system"}
        return [{"role": role[t["from"]], "content": t["value"]} for t in rec["conversations"]]
    inst = rec["instruction"]
    if rec.get("input"):
        inst = inst + "\n" + rec["input"]
    return [{"role": "user", "content": inst}, {"role": "assistant", "content": rec["output"]}]


def encode_chat(tokenizer, messages, max_len: int, system: str = SYSTEM_PROMPT):
    """Mã hoá hội thoại; chỉ token của câu trả lời (kèm </s>) được tính mất mát."""
    input_ids, labels = [], []
    for prompt, answer in split_turns(messages, system):
        p = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        a = tokenizer(f"{answer}{tokenizer.eos_token}", add_special_tokens=False)["input_ids"]
        input_ids += p + a
        labels += [IGNORE_INDEX] * len(p) + a
    return input_ids[:max_len], labels[:max_len]


def build_sft_dataset(tokenizer, paths, max_seq_length: int = 512, num_proc: int = None,
                      system: str = SYSTEM_PROMPT) -> datasets.Dataset:
    parts = []
    for p in _expand(paths):
        ds = datasets.load_dataset("json", data_files=p, split="train")
        cols = ds.column_names

        def enc(batch, cols=cols):
            out = {"input_ids": [], "labels": []}
            for i in range(len(batch[cols[0]])):
                rec = {k: batch[k][i] for k in batch}
                ids, lab = encode_chat(tokenizer, to_messages(rec), max_seq_length, system)
                out["input_ids"].append(ids)
                out["labels"].append(lab)
            return out
        parts.append(ds.map(enc, batched=True, num_proc=num_proc, remove_columns=ds.column_names,
                            desc=f"SFT {os.path.basename(p)}"))
    ds = datasets.concatenate_datasets(parts)
    return ds.filter(lambda x: any(l != IGNORE_INDEX for l in x["labels"]))


@dataclass
class SFTCollator:
    """Đệm động theo lô; nhãn đệm bằng IGNORE_INDEX. Mặt nạ chú ý được tính theo độ dài
    thật của từng mẫu nên token </s> cuối câu trả lời vẫn được chú ý dù trùng mã đệm."""
    pad_token_id: int

    def __call__(self, batch: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.as_tensor(b["input_ids"])
            lab[i, :k] = torch.as_tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


# ----------------------------------------------------------------- DPO
def build_preference_dataset(paths, system: str = SYSTEM_PROMPT) -> datasets.Dataset:
    """Dữ liệu ưu tiên {prompt hoặc messages, chosen, rejected} → định dạng của TRL:
    prompt đã áp mẫu hội thoại, chosen và rejected là câu trả lời."""
    from villm.prompts import build_prompt
    ds = datasets.concatenate_datasets(
        [datasets.load_dataset("json", data_files=p, split="train") for p in _expand(paths)])

    def fmt(rec):
        msgs = rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]
        return {"prompt": build_prompt(msgs, system), "chosen": rec["chosen"],
                "rejected": rec["rejected"]}
    return ds.map(fmt, remove_columns=[c for c in ds.column_names if c not in ("prompt", "chosen", "rejected")])
