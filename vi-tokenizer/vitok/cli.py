"""Giao diện dòng lệnh: python -m vitok <lệnh> [tham số]

  clean     làm sạch một nguồn dữ liệu thô thành JSONL
  dedup     khử trùng lặp gần đúng (MinHash LSH) nhiều tệp JSONL
  export    gộp JSONL thành tệp văn bản đầu vào huấn luyện
  train     huấn luyện tokenizer SentencePiece BPE
  merge     ghép từ vựng tiếng Việt vào tokenizer mô hình nền
  evaluate  đánh giá một hoặc nhiều tokenizer trên tệp văn bản
"""
import argparse
import json
import logging
import sys


def main(argv=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    ap = argparse.ArgumentParser(prog="vitok", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("clean")
    p.add_argument("--name", required=True)
    p.add_argument("--input", required=True, help="đường dẫn hoặc mẫu glob")
    p.add_argument("--kind", required=True, choices=["news", "wiki", "book", "law", "stock", "plain"])
    p.add_argument("--output", required=True)
    p.add_argument("--punct", action="store_true", help="chuẩn hoá dấu câu kiểu Moses")
    p.add_argument("--sample-files", type=int, default=0)

    p = sub.add_parser("dedup")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--num-perm", type=int, default=256)
    p.add_argument("--ngram", type=int, default=5)
    p.add_argument("--seed", type=int, default=73)

    p = sub.add_parser("export")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--one-line-per-doc", action="store_true")

    p = sub.add_parser("train")
    p.add_argument("--config", default="configs/vietnamese_sp_260615_3.json")
    p.add_argument("--input", nargs="+", help="ghi đè trường input của cấu hình")
    p.add_argument("--model-prefix")
    p.add_argument("--vocab-size", type=int)
    p.add_argument("--num-threads", type=int)
    p.add_argument("--input-sentence-size", type=int)

    p = sub.add_parser("merge")
    p.add_argument("--base", required=True, help="tokenizer.model của mô hình nền (LLaMA-2)")
    p.add_argument("--vi", required=True, help="tokenizer tiếng Việt .model")
    p.add_argument("--output", required=True)

    p = sub.add_parser("evaluate")
    p.add_argument("--models", nargs="+", required=True, help="tên=đường_dẫn.model")
    p.add_argument("--data", nargs="+", required=True, help="tên=tệp_văn_bản")
    p.add_argument("--baseline", help="tên mô hình dùng làm mốc độ dài tương đối")
    p.add_argument("--json")

    a = ap.parse_args(argv)
    if a.cmd == "clean":
        from vitok.corpus import clean_source
        out = clean_source(a.name, a.input, a.kind, a.output, a.punct, a.sample_files)
    elif a.cmd == "dedup":
        from vitok.dedup import dedup_files
        out = dedup_files(a.inputs, a.output, a.threshold, a.num_perm, a.ngram, a.seed)
    elif a.cmd == "export":
        from vitok.corpus import export_txt
        out = {"lines": export_txt(a.inputs, a.output, a.one_line_per_doc)}
    elif a.cmd == "train":
        from vitok.train import TrainConfig, train
        cfg = TrainConfig.from_json(a.config, input=a.input, model_prefix=a.model_prefix,
                                    vocab_size=a.vocab_size, num_threads=a.num_threads,
                                    input_sentence_size=a.input_sentence_size)
        out = {"model": train(cfg)}
    elif a.cmd == "merge":
        from vitok.merge import merge
        out = merge(a.base, a.vi, a.output)
    else:
        from vitok.evaluate import SPTokenizer, evaluate, read_lines
        models = dict(m.split("=", 1) for m in a.models)
        data = dict(d.split("=", 1) for d in a.data)
        out = {}
        for dname, dpath in data.items():
            lines = read_lines(dpath)
            toks = {m: SPTokenizer(p) for m, p in models.items()}
            base = sum(len(toks[a.baseline].ids(l)) for l in lines) if a.baseline else 0
            out[dname] = {m: evaluate(t, lines, base) for m, t in toks.items()}
            for m, r in out[dname].items():
                print(f"{dname:10s} {m:28s} token/từ={r['fertility']:.3f} ký tự/token={r['chars_per_token']:.2f} "
                      f"âm tiết 1 token={r['single_token_syllable_pct']:.1f}% byte={r['byte_token_pct']:.2f}% "
                      f"UNK={r['unk']} giải mã đúng={r['roundtrip_pct']:.1f}%", file=sys.stderr)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2 if a.cmd != "evaluate" else None)[:2000])


if __name__ == "__main__":
    main()
