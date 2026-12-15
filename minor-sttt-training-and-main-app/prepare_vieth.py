"""Chia ViEthSpeech thành train / validation / test theo BẢN GHI GỐC (tiền tố trước '_seg_').

- Mỗi bản ghi (một chương trình VTV5 / đài địa phương) nằm trọn trong 1 split.
- Loại câu có ký tự ngoài hệ chữ Latin (CJK, Thái, katakana: lỗi nhãn), nhãn rỗng, audio < 1 giây.
- Câu dev/test có nhãn trùng y hệt một câu train (câu mở đầu/kết thúc bản tin lặp lại) bị bỏ,
  để điểm số không đến từ việc thuộc lòng câu.

Chạy:  python prepare_vieth.py
"""
import json
import random
import re

import pyarrow as pa

from vieth_data import DATA_DIR, LANGS, SPLIT_DIR, clean_text

N_DEV = 500    # câu / ngôn ngữ (xấp xỉ)
N_TEST = 1000  # câu / ngôn ngữ (xấp xỉ)
SEED = 42
BAD_CHARS = re.compile(r"[^\x00-\x7fÀ-ɏḀ-ỿ–—‘-”€→]")


def read_meta(lang):
    from datasets import load_from_disk

    ds = load_from_disk(str(DATA_DIR / lang))
    paths, texts, durs = [], [], []
    for f in ds.cache_files:
        with pa.memory_map(f["filename"]) as src:
            t = pa.ipc.open_stream(src).read_all()
        paths += t["audio"].combine_chunks().field("path").to_pylist()
        texts += t["text"].to_pylist()
        durs += t["duration"].to_pylist()
    assert len(paths) == len(ds)
    return paths, texts, durs


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"train": {}, "validation": {}, "test": {}}
    stats = []
    for lang in LANGS:
        paths, texts, durs = read_meta(lang)
        recs, dropped = {}, 0
        for i, (p, t, d) in enumerate(zip(paths, texts, durs)):
            ct = clean_text(t)
            if not ct or d < 1.0 or BAD_CHARS.search(ct):
                dropped += 1
                continue
            recs.setdefault(re.sub(r"_seg_\d+.*$", "", p), []).append((i, ct))
        keys = sorted(recs)
        random.Random(SEED).shuffle(keys)
        assign = {"test": [], "validation": [], "train": []}
        n = {"test": 0, "validation": 0}
        for k in keys:
            s = "test" if n["test"] < N_TEST else "validation" if n["validation"] < N_DEV else "train"
            assign[s].append(k)
            if s in n:
                n[s] += len(recs[k])
        train_text = {t for k in assign["train"] for _, t in recs[k]}
        leak = 0
        for s in assign:
            rows = []
            for k in assign[s]:
                for i, t in recs[k]:
                    if s != "train" and t in train_text:
                        leak += 1
                        continue
                    rows.append(i)
            out[s][lang] = sorted(rows)
        hours = {s: sum(durs[i] for i in out[s][lang]) / 3600 for s in out}
        stats.append((lang, {s: (len(out[s][lang]), len(assign[s]), hours[s]) for s in out}, dropped, leak))
    for s, v in out.items():
        json.dump(v, open(SPLIT_DIR / f"{s}.json", "w"))
    print(f"{'lang':5} {'split':10} {'utts':>6} {'recs':>5} {'hours':>6}")
    for lang, st, dropped, leak in stats:
        for s, (u, r, h) in st.items():
            print(f"{lang:5} {s:10} {u:6d} {r:5d} {h:6.1f}")
        print(f"{lang:5} dropped bad/short: {dropped}, dev/test dup-of-train removed: {leak}")


if __name__ == "__main__":
    main()
