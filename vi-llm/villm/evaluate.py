"""Đánh giá: độ hỗn loạn (perplexity) trên văn bản và độ chính xác trắc nghiệm kiểu VMLU."""
import json
import math
from collections import defaultdict

import torch

from villm.infer import encode_prompt

LETTERS = "ABCDE"


@torch.no_grad()
def perplexity(model, tokenizer, texts, block_size: int = 512) -> dict:
    """Perplexity trên các văn bản, nối liền và cắt khối như lúc tiền huấn luyện."""
    ids = []
    for t in texts:
        ids += tokenizer(t)["input_ids"] + [tokenizer.eos_token_id]
    nll, n = 0.0, 0
    for i in range(0, len(ids) - 1, block_size):
        x = torch.tensor([ids[i:i + block_size + 1]], device=model.device)
        if x.shape[1] < 2:
            break
        out = model(input_ids=x[:, :-1])
        logits = out.logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0], x[0, 1:], reduction="sum")
        nll += loss.item()
        n += x.shape[1] - 1
    return {"tokens": n, "nll": nll / n, "ppl": math.exp(nll / n)}


def mcq_prompt(q: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q["choices"]))
    return (f"Chọn đáp án đúng cho câu hỏi trắc nghiệm sau, chỉ trả lời bằng một chữ cái.\n\n"
            f"{q['question']}\n{opts}\nĐáp án:")


@torch.no_grad()
def multiple_choice(model, tokenizer, path: str, use_chat: bool = True) -> dict:
    """Mỗi dòng JSONL: {"question", "choices": [...], "answer": "A".."E", "category"}.
    Mô hình chọn đáp án có xác suất token chữ cái cao nhất ở vị trí tiếp theo."""
    letter_ids = [tokenizer(f"{l}", add_special_tokens=False)["input_ids"][-1] for l in LETTERS]
    by_cat = defaultdict(lambda: [0, 0])
    with open(path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            p = mcq_prompt(q)
            ids = encode_prompt(tokenizer, [{"role": "user", "content": p}]) if use_chat else tokenizer(p)["input_ids"]
            logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1]
            k = len(q["choices"])
            pred = LETTERS[int(torch.argmax(logits[letter_ids[:k]]))]
            c = by_cat[q.get("category", "all")]
            c[0] += pred == q["answer"]
            c[1] += 1
    res = {cat: 100 * a / n for cat, (a, n) in by_cat.items()}
    res["average"] = sum(res.values()) / len(res)
    return res
