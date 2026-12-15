"""Giao diện dòng lệnh: python -m villm <lệnh> [tham số]

  pt        tiền huấn luyện tiếp tục (CPT) theo tệp cấu hình YAML
  sft       tinh chỉnh có giám sát (SFT)
  dpo       căn chỉnh theo ưu tiên (DPO)
  merge     gộp LoRA vào mô hình nền, lưu mô hình hoàn chỉnh
  chat      hội thoại thử với mô hình
  ppl       tính perplexity trên tệp văn bản
  mcq       đánh giá trắc nghiệm (định dạng VMLU)
  mt2inst   chuyển cặp câu song ngữ thành dữ liệu chỉ dẫn dịch
  clean     làm sạch dữ liệu chỉ dẫn kiểu Alpaca, tách tập kiểm định
"""
import argparse
import json
import logging


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    ap = argparse.ArgumentParser(prog="villm", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pt", "sft", "dpo"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--set", nargs="*", default=[], help="ghi đè, ví dụ train.learning_rate=1e-4")
    p = sub.add_parser("merge")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dtype", default="bfloat16")
    for name in ("chat", "ppl", "mcq"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--dtype", default="bfloat16")
        if name == "chat":
            p.add_argument("--prompt", required=True)
            p.add_argument("--max-new-tokens", type=int, default=512)
        else:
            p.add_argument("--data", required=True)
    p = sub.add_parser("mt2inst")
    p.add_argument("--en", required=True)
    p.add_argument("--vi", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=73)
    p = sub.add_parser("clean")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--eval-output")
    p.add_argument("--n-eval", type=int, default=100)
    p.add_argument("--keep-translation", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd in ("pt", "sft", "dpo"):
        from villm import train
        cfg = train.load_config(a.config, a.set)
        out = {"pt": train.run_pretrain, "sft": train.run_sft, "dpo": train.run_dpo}[a.cmd](cfg)
        print(json.dumps({"output": out}, ensure_ascii=False))
    elif a.cmd == "merge":
        from villm.merge import merge_lora
        print(json.dumps(merge_lora(a.base, a.adapter, a.output, a.dtype), ensure_ascii=False))
    elif a.cmd in ("chat", "ppl", "mcq"):
        import torch
        from transformers import AutoModelForCausalLM
        from villm.modeling import load_tokenizer
        tok = load_tokenizer(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype),
                                                     device_map="auto").eval()
        if a.cmd == "chat":
            from villm.infer import chat
            print(chat(model, tok, [{"role": "user", "content": a.prompt}], a.max_new_tokens))
        elif a.cmd == "ppl":
            from villm.evaluate import perplexity
            with open(a.data, encoding="utf-8") as f:
                print(json.dumps(perplexity(model, tok, [l for l in f if l.strip()])))
        else:
            from villm.evaluate import multiple_choice
            print(json.dumps(multiple_choice(model, tok, a.data), ensure_ascii=False))
    elif a.cmd == "mt2inst":
        from villm.instructions import mt_pairs_to_instructions, read_parallel, write_jsonl
        n = write_jsonl(mt_pairs_to_instructions(read_parallel(a.en, a.vi), a.seed), a.output)
        print(json.dumps({"records": n}))
    else:
        from villm.instructions import clean_alpaca, read_json_any, split_eval, write_jsonl
        recs = clean_alpaca(read_json_any(a.input), drop_translation=not a.keep_translation)
        train, ev = split_eval(recs, a.n_eval) if a.eval_output else (recs, [])
        write_jsonl(train, a.output)
        if a.eval_output:
            write_jsonl(ev, a.eval_output)
        print(json.dumps({"train": len(train), "eval": len(ev)}))


if __name__ == "__main__":
    main()
