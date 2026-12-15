"""Đánh giá model speech translation (tiếng dân tộc -> tiếng Việt) trên test ViEthSpeech, tách theo ngôn ngữ.

  python vieth_eval.py --kind whisper  --model whisper_train/outputs_phowhisper_medium_vieth --name phowhisper-medium
  python vieth_eval.py --kind seamless --model seamless_train/outputs_seamless_medium_vieth  --name seamless-medium
  python vieth_eval.py --summary      # gộp results/*.json thành results/summary.md
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vieth_data import LANG_NAMES, LANGS, clean_text, load_split

RES = Path(__file__).resolve().parent / "results"


def scores(refs, hyps):
    import jiwer
    import sacrebleu

    return {"bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
            "wer": round(100 * jiwer.wer(refs, [h or "<empty>" for h in hyps]), 2)}


def build(kind, path):
    if kind == "whisper":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()

        def run(wavs):
            x = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
            out = model.generate(x.cuda().to(torch.bfloat16), language="vi", task="transcribe", max_new_tokens=225)
            return proc.batch_decode(out, skip_special_tokens=True)
    else:
        from transformers import SeamlessM4TForSpeechToText, SeamlessM4TProcessor

        proc = SeamlessM4TProcessor.from_pretrained(path)
        model = SeamlessM4TForSpeechToText.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()

        def run(wavs):
            x = proc(audio=wavs, sampling_rate=16000, return_tensors="pt", padding=True)
            x = {k: (v.cuda().to(torch.bfloat16) if v.is_floating_point() else v.cuda()) for k, v in x.items()}
            out = model.generate(**x, tgt_lang="vie", max_new_tokens=256)
            return proc.batch_decode(out, skip_special_tokens=True)
    return model, run


def evaluate(a):
    model, run = build(a.kind, a.model)
    params = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    summary = {"name": a.name, "kind": a.kind, "model": a.model, "params_M": params, "langs": {}}
    all_r, all_h = [], []
    RES.mkdir(exist_ok=True)
    tsv = open(RES / f"{a.name}.hyp.tsv", "w")
    tsv.write("lang\tref\thyp\n")
    t0, audio_s = time.time(), 0.0
    for lang in LANGS:
        ds = load_split(a.split, langs=[lang], limit_per_lang=a.limit)
        refs, hyps = [], []
        for s in range(0, len(ds), a.batch_size):
            b = ds[s:s + a.batch_size]
            wavs = [np.asarray(x["array"], dtype=np.float32) for x in b["audio"]]
            audio_s += sum(len(w) for w in wavs) / 16000
            with torch.inference_mode():
                hyps += [clean_text(h) for h in run(wavs)]
            refs += [clean_text(t) for t in b["text"]]
        for r, h in zip(refs, hyps):
            tsv.write(f"{lang}\t{r}\t{h}\n")
        summary["langs"][lang] = {"n": len(refs), **scores(refs, hyps)}
        print(lang, summary["langs"][lang], flush=True)
        all_r += refs
        all_h += hyps
    summary["all"] = {"n": len(all_r), **scores(all_r, all_h)}
    summary["rtf"] = round((time.time() - t0) / audio_s, 4)
    json.dump(summary, open(RES / f"{a.name}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary["all"]), "rtf", summary["rtf"])


def write_summary():
    rows = [json.load(open(f)) for f in sorted(RES.glob("*.json"))]
    rows.sort(key=lambda r: -r["all"]["bleu"])
    best = lambda k, key: max(r[k][key] if k == "all" else r["langs"][k][key] for r in rows)
    fmt = lambda v, b: f"**{v:.2f}**" if v == b else f"{v:.2f}"
    o = ["# ViEthSpeech: tiếng dân tộc → văn bản tiếng Việt", "",
         "Tập **test**, chia theo bản ghi (chương trình không xuất hiện khi train). "
         "BLEU / chrF: càng **cao** càng tốt. **In đậm** = tốt nhất trong cột.", "",
         "## Tổng (3 ngôn ngữ)", "", "| Model | Tham số (M) | BLEU | chrF | WER |", "|---|---:|---:|---:|---:|"]
    for i, r in enumerate(rows):
        n = f"🏆 **{r['name']}**" if i == 0 else r["name"]
        o.append(f"| {n} | {r['params_M']} | {fmt(r['all']['bleu'], best('all', 'bleu'))} | "
                 f"{fmt(r['all']['chrf'], best('all', 'chrf'))} | {r['all']['wer']:.2f} |")
    o += ["", "## BLEU theo ngôn ngữ", "",
          "| Model | " + " | ".join(f"{LANG_NAMES[l]} (`{l}`)" for l in LANGS) + " |",
          "|---|" + "---:|" * len(LANGS)]
    for r in rows:
        o.append(f"| {r['name']} | " + " | ".join(fmt(r["langs"][l]["bleu"], best(l, "bleu")) for l in LANGS) + " |")
    o += ["", "## chrF theo ngôn ngữ", "", "| Model | " + " | ".join(LANG_NAMES[l] for l in LANGS) + " |",
          "|---|" + "---:|" * len(LANGS)]
    for r in rows:
        o.append(f"| {r['name']} | " + " | ".join(fmt(r["langs"][l]["chrf"], best(l, "chrf")) for l in LANGS) + " |")
    o += ["", "WER chỉ để tham khảo: với bài toán dịch, câu đúng nghĩa nhưng khác cách diễn đạt vẫn bị tính là lỗi.", ""]
    (RES / "summary.md").write_text("\n".join(o))
    print("\n".join(o))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["whisper", "seamless"])
    p.add_argument("--model")
    p.add_argument("--name")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    write_summary() if a.summary else evaluate(a)
