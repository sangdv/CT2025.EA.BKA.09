"""Kiểm thử: python -m pytest -q tests  (chạy trên CPU với mô hình tí hon)"""
import json
import os

import torch
from transformers import AutoModelForCausalLM

from tests.conftest import VI_TOK, train_section
from villm.data import IGNORE_INDEX, SFTCollator, build_pretrain_dataset, encode_chat, to_messages
from villm.instructions import clean_alpaca, mt_pairs_to_instructions
from villm.modeling import expand_vocab, load_tokenizer, lora_trainable_formula
from villm.prompts import build_prompt

LORA = dict(r=8, alpha=32, dropout=0.05, modules_to_save=["embed_tokens", "lm_head"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def test_prompt_matches_original_template():
    original = ("[INST] <<SYS>>\nYou are a helpful assistant. Bạn là một trợ lý hữu ích.\n"
                "<</SYS>>\n\n{instruction} [/INST]")
    assert build_prompt([{"role": "user", "content": "Xin chào"}]) == original.format(instruction="Xin chào")


def test_sft_encoding_matches_original():
    tok = load_tokenizer(VI_TOK)
    rec = {"instruction": "Thủ đô của Việt Nam là gì?", "input": "Trả lời ngắn.", "output": "Hà Nội."}
    ids, lab = encode_chat(tok, to_messages(rec), 512)
    src = tok("[INST] <<SYS>>\nYou are a helpful assistant. Bạn là một trợ lý hữu ích.\n<</SYS>>\n\n"
              "Thủ đô của Việt Nam là gì?\nTrả lời ngắn. [/INST]")["input_ids"]
    tgt = tok("Hà Nội.</s>", add_special_tokens=False)["input_ids"]
    assert ids == src + tgt and lab == [IGNORE_INDEX] * len(src) + tgt and ids[-1] == tok.eos_token_id


def test_multiturn_masks_only_answers():
    tok = load_tokenizer(VI_TOK)
    msgs = [{"role": "user", "content": "Xin chào"}, {"role": "assistant", "content": "Chào bạn!"},
            {"role": "user", "content": "Bạn là ai?"}, {"role": "assistant", "content": "Tôi là trợ lý."}]
    ids, lab = encode_chat(tok, msgs, 512)
    kept = tok.decode([t for t in lab if t != IGNORE_INDEX])
    assert "Chào bạn!" in kept and "Tôi là trợ lý." in kept and "Xin chào" not in kept


def test_collator_attends_final_eos():
    b = SFTCollator(pad_token_id=2)([{"input_ids": [1, 5, 2], "labels": [-100, 5, 2]},
                                      {"input_ids": [1, 6], "labels": [-100, 6]}])
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]] and b["labels"][1, 2] == IGNORE_INDEX


def test_pretrain_blocks(tiny):
    tok = load_tokenizer(VI_TOK)
    ds = build_pretrain_dataset(tok, [str(tiny / "data" / "pt.txt")], block_size=64)
    assert len(ds) > 0 and all(len(x) == 64 for x in ds["input_ids"])
    assert tok.eos_token_id in ds[0]["input_ids"] and ds[0]["labels"] == ds[0]["input_ids"]


def test_expand_vocab_mean(tiny):
    m = AutoModelForCausalLM.from_pretrained(tiny / "base")
    old = m.get_input_embeddings().weight[:32000].mean(0).clone()
    assert expand_vocab(m, 45449) == 13449
    w = m.get_input_embeddings().weight
    assert w.shape[0] == 45449 and torch.allclose(w[45000], old, atol=1e-6)


def test_lora_param_formula():
    # LLaMA-2-7B: hidden 4096, FFN 11008, 32 lớp, từ vựng 45.449
    assert lora_trainable_formula(4096, 11008, 32, 45449, 8) == 32 * 624640 + 2 * 45449 * 4096


def _cfg(tiny, name, base, **train):
    return {"model": {"base": str(base), "tokenizer": VI_TOK, "dtype": "float32", "attn": "eager"},
            "lora": dict(LORA), "train": train_section(tiny / name, **train)}


def test_pipeline_pt_sft_merge_dpo(tiny):
    from villm.evaluate import perplexity
    from villm.infer import chat
    from villm.merge import merge_lora
    from villm.modeling import count_parameters
    from villm.train import run_dpo, run_pretrain, run_sft
    # 1. CPT
    cfg = _cfg(tiny, "pt", tiny / "base")
    cfg["data"] = {"train_files": [str(tiny / "data" / "pt.txt")], "block_size": 64, "validation_split": 0.1}
    out = run_pretrain(cfg)
    assert os.path.exists(os.path.join(out, "adapter_model.safetensors"))
    hist = json.load(open(os.path.join(out, "villm_config.json")))
    assert hist["lora"]["r"] == 8
    # 2. gộp LoRA và kiểm tra gộp không làm đổi đầu ra
    merged = tiny / "pt_merged"
    info = merge_lora(str(tiny / "base"), out, str(merged), dtype="float32")
    assert info["vocab"] == 45449
    from peft import PeftModel
    tok = load_tokenizer(VI_TOK)
    base = AutoModelForCausalLM.from_pretrained(tiny / "base")
    expand_vocab(base, len(tok))
    peft_m = PeftModel.from_pretrained(base, out).eval()
    mm = AutoModelForCausalLM.from_pretrained(merged).eval()
    x = torch.tensor([tok("Hà Nội là thủ đô")["input_ids"]])
    with torch.no_grad():
        assert torch.allclose(peft_m(x).logits, mm(x).logits, atol=1e-4)
    # 3. SFT trên mô hình CPT đã gộp
    cfg = _cfg(tiny, "sft", merged)
    cfg["lora"].update(r=16, alpha=32)
    cfg["data"] = {"train_files": [str(tiny / "data" / "sft.jsonl")], "max_seq_length": 128}
    sft_out = run_sft(cfg)
    sft_merged = tiny / "sft_merged"
    merge_lora(str(merged), sft_out, str(sft_merged), dtype="float32")
    model = AutoModelForCausalLM.from_pretrained(sft_merged).eval()
    assert isinstance(chat(model, tok, [{"role": "user", "content": "Xin chào"}], max_new_tokens=5), str)
    assert perplexity(model, tok, ["Hà Nội là thủ đô của Việt Nam."], 32)["ppl"] > 1
    # 4. DPO trên mô hình chat
    cfg = _cfg(tiny, "dpo", sft_merged, max_steps=2, per_device_train_batch_size=2, beta=0.1,
               max_length=128, max_prompt_length=64)
    cfg["lora"].pop("modules_to_save")
    cfg["data"] = {"train_files": [str(tiny / "data" / "pref.jsonl")]}
    dpo_out = run_dpo(cfg)
    assert os.path.exists(os.path.join(dpo_out, "adapter_model.safetensors"))


def test_mcq_and_trainable_count(tiny):
    from peft import PeftModel  # noqa: F401
    from villm.evaluate import multiple_choice
    from villm.modeling import apply_lora, count_parameters
    tok = load_tokenizer(VI_TOK)
    m = AutoModelForCausalLM.from_pretrained(tiny / "base")
    expand_vocab(m, len(tok))
    cfg = m.config
    pm = apply_lora(m, 8, 32, 0.05, LORA["target_modules"], LORA["modules_to_save"], False)
    assert count_parameters(pm)["trainable"] == lora_trainable_formula(
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, len(tok), 8)
    q = tiny / "data" / "mcq.jsonl"
    q.write_text(json.dumps({"question": "1 + 1 = ?", "choices": ["1", "2", "3", "4"], "answer": "B",
                             "category": "STEM"}, ensure_ascii=False) + "\n", encoding="utf-8")
    r = multiple_choice(pm.eval(), tok, str(q))
    assert 0 <= r["average"] <= 100


def test_instruction_builders():
    rec = mt_pairs_to_instructions([{"en": "Thank you", "vi": "Cảm ơn"}] * 10)
    assert all(r["output"] in ("Thank you", "Cảm ơn") and r["input"] != r["output"] for r in rec)
    c = clean_alpaca([{"instruction": "Giải​ thích", "input": "", "output": "Được  thôi"},
                      {"instruction": "Dịch câu sau sang tiếng Anh", "input": "x", "output": "y"}])
    assert c == [{"instruction": "Giải thích", "input": "", "output": "Được thôi"}]
