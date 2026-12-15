"""Chấm lại mọi results/*.hyp.tsv với cùng một chuẩn (canon_tone), tách theo nhóm dữ liệu,
và in bảng so sánh. Kết quả ghi vào results/summary.md.

  python rescore.py
"""
import csv
import json
from pathlib import Path

from asr_common import canon_tone, wer_cer
from prepare_data import POOLED, SPLIT_DIR

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def main():
    src = {}
    for s in ("dev", "test"):
        for l in open(SPLIT_DIR / f"{s}.jsonl"):
            r = json.loads(l)
            src[str(r["idx"])] = "pooled" if r["src"] in POOLED else "podcast"
    rows_out = []
    for tsv in sorted(RES.glob("*.hyp.tsv")):
        name = tsv.name[: -len(".hyp.tsv")]
        meta = json.load(open(RES / f"{name}.json")) if (RES / f"{name}.json").exists() else {}
        rows = list(csv.DictReader(open(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
        refs = [r["ref"] or "" for r in rows]
        hyps = [r["hyp"] or "" for r in rows]
        w, c = wer_cer(refs, hyps)
        parts = {}
        for g in ("podcast", "pooled"):
            sel = [i for i, r in enumerate(rows) if src.get(r["id"]) == g]
            if sel:
                parts[g] = wer_cer([refs[i] for i in sel], [hyps[i] for i in sel])[0]
        meta.update({"name": name, "n": len(rows), "wer": round(w, 2), "cer": round(c, 2),
                     **{f"wer_{g}": round(v, 2) for g, v in parts.items()}})
        json.dump(meta, open(RES / f"{name}.json", "w"), ensure_ascii=False, indent=1)
        rows_out.append(meta)

    (RES / "summary.md").write_text(render_summary({m["name"]: m for m in rows_out}))
    print((RES / "summary.md").read_text())


def _fmt(v, best=None, nd=2):
    if v is None or v == "":
        return "—"
    t = f"{v:.{nd}f}" if isinstance(v, float) else str(v)
    return f"**{t}**" if best is not None and v == best else t


def render_summary(R: dict) -> str:
    """Bản tóm tắt ngắn: thuật ngữ, bảng kết quả chính, baseline theo kích thước, biến thể Zipformer."""
    g = R.get
    ZBEST = "zipformer_ft_e4avg2_beam4"
    o = ["# Kết quả ASR tiếng Việt — OpenViSpeech", "",
         "Tập **test**: 2000 câu (6.5 giờ). Số liệu là **% lỗi** (càng thấp càng tốt). **In đậm** = tốt nhất trong cột.", "",
         "| Thuật ngữ | Ý nghĩa |", "|---|---|",
         "| Zero-shot | Mô hình gốc, chưa train thêm |",
         "| Fine-tune (FT) | Đã train thêm trên tập train của OpenViSpeech (175 giờ) |",
         "| Podcast | Hội thoại tự nhiên từ các tập podcast/talkshow. Tập trong test **không xuất hiện** khi train. Chiếm 77% tập test |",
         "| Gộp (pooled) | Giọng đọc từ nhiều nguồn trộn lẫn (Common Voice, sách nói…). Dễ hơn, có thể đã nằm trong dữ liệu pretrain |",
         "| WER / CER | Tỷ lệ lỗi theo từ / theo ký tự |", ""]

    main = [("Zipformer-vi", "zipformer_zeroshot_greedy", ZBEST),
            ("PhoWhisper-medium", "phowhisper-medium_zeroshot", "phowhisper-medium_ft"),
            ("PhoWhisper-small", "phowhisper-small_zeroshot", "phowhisper-small_ft")]
    main = sorted([m for m in main if g(m[1]) and g(m[2])], key=lambda m: g(m[2])["wer"])
    if main:
        col = lambda f: min(f(m) for m in main)
        b = {k: col(f) for k, f in {
            "p": lambda m: g(m[2])["params_M"], "zs": lambda m: g(m[1])["wer"], "ft": lambda m: g(m[2])["wer"],
            "cer": lambda m: g(m[2])["cer"], "pod": lambda m: g(m[2])["wer_podcast"],
            "poo": lambda m: g(m[2])["wer_pooled"]}.items()}
        o += ["## Kết quả chính", "",
              "| Mô hình | Tham số (M) | WER zero-shot | **WER fine-tune** | CER fine-tune | WER podcast (FT) | WER gộp (FT) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for i, (lab, zs, ft) in enumerate(main):
            z, f = g(zs), g(ft)
            o.append(f"| {'🏆 **' + lab + '**' if i == 0 else lab} | {_fmt(f['params_M'], b['p'], 1)} | "
                     f"{_fmt(z['wer'], b['zs'])} | {_fmt(f['wer'], b['ft'])} | {_fmt(f['cer'], b['cer'])} | "
                     f"{_fmt(f['wer_podcast'], b['pod'])} | {_fmt(f['wer_pooled'], b['poo'])} |")
        o.append("")
        base, best = g("phowhisper-medium_zeroshot"), g(ZBEST)
        if base and best:
            d = base["wer"] - best["wer"]
            o += ["**Kết luận:**", "",
                  f"- **Zipformer-vi fine-tune tốt nhất** với WER {best['wer']:.2f}%. So với baseline mạnh nhất "
                  f"(PhoWhisper-medium zero-shot, {base['wer']:.2f}%), số lỗi giảm **{100 * d / base['wer']:.1f}%**, "
                  "dù mô hình nhỏ hơn 11 lần.",
                  "- Fine-tune giảm WER khoảng **40%** cho cả ba mô hình.",
                  "- Zipformer đều nhau giữa podcast và phần gộp. PhoWhisper kém hơn rõ trên podcast (hội thoại tự nhiên).", ""]

    pw = [m for m in (g(f"phowhisper-{s}_zeroshot") for s in ("tiny", "base", "small", "medium", "large")) if m]
    if pw:
        bw = min(m["wer"] for m in pw)
        o += ["## Baseline: PhoWhisper zero-shot theo kích thước", "",
              "| Mô hình | Tham số (M) | WER |", "|---|---:|---:|"]
        o += [f"| {m['model'].split('/')[-1]} | {m['params_M']} | {_fmt(m['wer'], bw)} |" for m in pw]
        o += ["", "Medium là baseline tốt nhất. Large không tốt hơn mà chậm hơn khoảng 2 lần.", ""]

    zv = [(c, d, g(f"zipformer_ft_{k}_{m}_dev"), g(f"zipformer_ft_{k}_{m}"))
          for k, c in (("e4avg2", "Avg epoch 3–4"), ("e10avg3", "Avg epoch 8–10"))
          for m, d in (("beam4", "Beam 4"), ("greedy", "Greedy"))]
    zv = [z for z in zv if z[2] and z[3]]
    if zv:
        bd, bt = min(z[2]["wer"] for z in zv), min(z[3]["wer"] for z in zv)
        o += ["## Zipformer fine-tune: chọn checkpoint", "",
              "| Checkpoint | Decode | WER dev | WER test |", "|---|---|---:|---:|"]
        o += [f"| {c} | {d} | {_fmt(dv['wer'], bd)} | {_fmt(t['wer'], bt)} |" for c, d, dv, t in zv]
        o += ["", "Train 10 epoch nhưng tốt nhất ở epoch 3–4. Sau đó mô hình overfit nhẹ, nên khoảng 4 epoch là đủ.", ""]
    return "\n".join(o)



if __name__ == "__main__":
    main()
