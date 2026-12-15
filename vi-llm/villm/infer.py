"""Sinh câu trả lời hội thoại với mô hình đã huấn luyện."""
import torch

from villm.prompts import SYSTEM_PROMPT, split_turns, user_turn


def encode_prompt(tokenizer, messages, system: str = SYSTEM_PROMPT):
    """Mã hoá lời nhắc giống hệt cách mã hoá khi huấn luyện SFT (từng lượt một)."""
    msgs = list(messages)
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    ids = []
    for p, a in split_turns(msgs[:-1], system):
        ids += tokenizer(p)["input_ids"] + tokenizer(f"{a}{tokenizer.eos_token}", add_special_tokens=False)["input_ids"]
    ids += tokenizer(user_turn(msgs[-1]["content"], system if len(msgs) == 1 else None))["input_ids"]
    return ids


@torch.no_grad()
def chat(model, tokenizer, messages, max_new_tokens: int = 512, temperature: float = 0.2,
         top_p: float = 0.9, top_k: int = 40, repetition_penalty: float = 1.1, system: str = SYSTEM_PROMPT) -> str:
    ids = torch.tensor([encode_prompt(tokenizer, messages, system)], device=model.device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                         do_sample=temperature > 0, temperature=temperature or None, top_p=top_p, top_k=top_k,
                         repetition_penalty=repetition_penalty, eos_token_id=tokenizer.eos_token_id,
                         pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
