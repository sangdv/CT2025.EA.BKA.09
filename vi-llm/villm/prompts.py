"""Mẫu hội thoại (chat template) theo định dạng LLaMA-2-Chat, có lời nhắc hệ thống song ngữ."""
from typing import Dict, List

SYSTEM_PROMPT = "You are a helpful assistant. Bạn là một trợ lý hữu ích."
B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"

Message = Dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}


def user_turn(content: str, system: str = None) -> str:
    """Phần lời người dùng của một lượt (không gồm <s>, do tokenizer tự thêm)."""
    if system is not None:
        content = B_SYS + system + E_SYS + content
    return f"{B_INST} {content} {E_INST}"


def split_turns(messages: List[Message], system: str = SYSTEM_PROMPT):
    """Tách hội thoại thành các cặp (lời nhắc, câu trả lời). Lời nhắc hệ thống
    (mặc định hoặc lấy từ tin nhắn role=system) được gắn vào lượt đầu tiên."""
    msgs = list(messages)
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    pairs = []
    for i in range(0, len(msgs) - 1, 2):
        u, a = msgs[i], msgs[i + 1]
        if u["role"] != "user" or a["role"] != "assistant":
            raise ValueError("Hội thoại phải xen kẽ user/assistant")
        pairs.append((user_turn(u["content"], system if i == 0 else None), a["content"]))
    return pairs


def build_prompt(messages: List[Message], system: str = SYSTEM_PROMPT) -> str:
    """Chuỗi lời nhắc (dạng văn bản) để mô hình sinh câu trả lời cho lượt người dùng cuối."""
    msgs = list(messages)
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    if not msgs or msgs[-1]["role"] != "user":
        raise ValueError("Tin nhắn cuối phải là của người dùng")
    text = ""
    for prompt, answer in split_turns(msgs[:-1], system):
        text += f"{prompt} {answer} </s><s>"
    return text + user_turn(msgs[-1]["content"], system if len(msgs) == 1 else None)
