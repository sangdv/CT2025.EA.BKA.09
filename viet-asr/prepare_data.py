"""Chuẩn bị dữ liệu OpenViSpeech cho cả Whisper (HF) và Zipformer (icefall/lhotse).

1. Chuẩn hoá nhãn (NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng); bỏ câu chứa <unk>.
2. Chia train/dev/test theo nhóm nguồn: mỗi tập podcast nằm trọn trong một split; nguồn gộp
   nhiều người nói (Common Voice, ...) lấy mẫu theo câu; câu train trùng nhãn với dev/test bị loại.
   Seed cố định.
3. Ghi splits/{train,dev,test}.jsonl: idx (chỉ số trong HF dataset), text, duration, src.
4. Tính fbank 80 chiều (lhotse) -> data/fbank/openvi_cuts_{split}.jsonl.gz
5. Bản manifest chữ hoa cho Zipformer -> data/fbank/zipformer/openvi_cuts_{split}.jsonl.gz

Chạy:  python prepare_data.py --num-workers 24
"""
import argparse
import json
import random
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "OpenViSpeech" / "train"
SPLIT_DIR = ROOT / "splits"
FBANK_DIR = ROOT / "data" / "fbank"


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    if "<unk>" in s:  # 205 câu có đoạn không nghe rõ -> nhãn không đầy đủ, bỏ
        return ""
    s = re.sub(r"[^\w\s]", " ", s)  # bỏ dấu câu, giữ chữ có dấu tiếng Việt
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


POOLED = {"common_voice_vi", "database_sa", "other", "Chapter"}  # nhóm gộp nhiều người nói


def source_of(path: str) -> str:
    """Tên nhóm nguồn (tập podcast / corpus) suy ra từ tên file audio."""
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"[_\-]?\d.*$", "", stem) or "other"


def make_splits(n_dev: int, n_test: int, seed: int, pooled_frac: float = 0.25):
    """Chia theo nhóm: các tập podcast được đưa NGUYÊN tập vào test/dev (không lộ người nói/
    chủ đề sang train); các nhóm gộp nhiều người (Common Voice, ...) thì lấy mẫu theo câu.
    Câu train trùng transcript với dev/test bị loại khỏi train."""
    from datasets import Audio, load_from_disk

    ds = load_from_disk(str(DATA_DIR)).cast_column("audio", Audio(decode=False))
    texts, durs = ds["text"], ds["duration"]
    import pyarrow as pa  # đọc cột path mà không giải mã audio
    paths = []
    for f in ds.cache_files:
        with pa.memory_map(f["filename"]) as src:
            paths += pa.ipc.open_stream(src).read_all()["audio"].combine_chunks().field("path").to_pylist()
    assert len(paths) == len(texts)

    rows = []
    for i, t in enumerate(texts):
        nt = normalize_text(t)
        if nt:
            rows.append({"idx": i, "text": nt, "duration": durs[i], "src": source_of(paths[i])})

    rng = random.Random(seed)
    groups = {}
    for r in rows:
        groups.setdefault(r["src"], []).append(r)
    episodes = sorted(g for g in groups if g not in POOLED and 20 <= len(groups[g]) <= 400)
    rng.shuffle(episodes)
    pooled = sorted((r for g in POOLED for r in groups.get(g, [])), key=lambda r: r["idx"])
    rng.shuffle(pooled)

    split_of = {}
    for name, n in (("test", n_test), ("dev", n_dev)):
        n_ep = int(n * (1 - pooled_frac))
        cnt = 0
        while cnt < n_ep and episodes:
            g = episodes.pop()
            for r in groups[g]:
                split_of[r["idx"]] = name
            cnt += len(groups[g])
        n_pool = n - cnt
        for r in pooled[:n_pool]:
            split_of[r["idx"]] = name
        pooled = pooled[n_pool:]

    heldout_text = {r["text"] for r in rows if split_of.get(r["idx"]) in ("dev", "test")}
    SPLIT_DIR.mkdir(exist_ok=True)
    out = {s: open(SPLIT_DIR / f"{s}.jsonl", "w") for s in ("train", "dev", "test")}
    dropped = 0
    for r in rows:
        s = split_of.get(r["idx"], "train")
        if s == "train" and r["text"] in heldout_text:
            dropped += 1
            continue
        out[s].write(json.dumps(r, ensure_ascii=False) + "\n")
    for f in out.values():
        f.close()
    print(f"dropped {dropped} train utts sharing text with dev/test")
    for s in out:
        rs = [json.loads(l) for l in open(SPLIT_DIR / f"{s}.jsonl")]
        n_ep = len({r["src"] for r in rs if r["src"] not in POOLED})
        print(f"{s}: {len(rs)} utts, {sum(r['duration'] for r in rs) / 3600:.1f} h, {n_ep} episode groups")
    tr = {json.loads(l)["src"] for l in open(SPLIT_DIR / "train.jsonl")} - POOLED
    te = {json.loads(l)["src"] for l in open(SPLIT_DIR / "test.jsonl")} - POOLED
    print("episode overlap train/test:", len(tr & te))


def _fbank_worker(args):
    """Tính fbank cho 1 khối chỉ số, ghi ra 1 file lilcom riêng."""
    split, chunk_id, rows = args
    import io

    import numpy as np
    import soundfile as sf
    import librosa
    from datasets import Audio, load_from_disk
    from lhotse import Fbank, FbankConfig, LilcomChunkyWriter, MonoCut, SupervisionSegment
    from lhotse.features.base import Features

    ds = load_from_disk(str(DATA_DIR)).cast_column("audio", Audio(decode=False))
    extractor = Fbank(FbankConfig(num_mel_bins=80))
    path = FBANK_DIR / f"feats_{split}_{chunk_id:04d}.lca"
    cuts, n_fail = [], 0
    with LilcomChunkyWriter(str(path)) as writer:
        for r in rows:
            try:
                b = ds[r["idx"]]["audio"]["bytes"]
                wav, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
                wav = wav.mean(axis=1)
                if sr != 16000:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                    sr = 16000
            except Exception:
                n_fail += 1
                continue
            dur = len(wav) / sr
            if dur < 0.3:
                n_fail += 1
                continue
            feats = extractor.extract(wav, sr)
            storage_key = writer.write(f"{split}-{r['idx']}", feats)
            cid = f"openvi-{r['idx']}"
            f = Features(
                type="kaldi-fbank", num_frames=feats.shape[0], num_features=feats.shape[1],
                frame_shift=extractor.frame_shift, sampling_rate=sr, start=0, duration=dur,
                storage_type="lilcom_chunky", storage_path=str(path), storage_key=storage_key,
                recording_id=cid, channels=0,
            )
            sup = SupervisionSegment(id=cid, recording_id=cid, start=0, duration=dur,
                                     channel=0, text=r["text"], language="vi")
            cuts.append(MonoCut(id=cid, start=0, duration=dur, channel=0,
                                supervisions=[sup], features=f).to_dict())
    return cuts, n_fail


def make_fbank(num_workers: int, chunk: int = 500):
    """Tính fbank 1 lần cho mọi utterance (của cả 3 split), rồi ghi cut theo từng split."""
    from lhotse import CutSet

    FBANK_DIR.mkdir(parents=True, exist_ok=True)
    all_path = FBANK_DIR / "openvi_cuts_all.jsonl.gz"
    split_rows = {s: [json.loads(l) for l in open(SPLIT_DIR / f"{s}.jsonl")] for s in ("train", "dev", "test")}
    if not all_path.exists():
        rows = sorted((r for rs in split_rows.values() for r in rs), key=lambda r: r["idx"])
        jobs = [("all", i // chunk, rows[i:i + chunk]) for i in range(0, len(rows), chunk)]
        all_cuts, fails = [], 0
        with ProcessPoolExecutor(num_workers) as ex:
            for k, (c, nf) in enumerate(ex.map(_fbank_worker, jobs)):
                all_cuts += c
                fails += nf
                if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                    print(f"{k + 1}/{len(jobs)} chunks", flush=True)
        CutSet.from_dicts(all_cuts).to_file(all_path)
        print(f"all: {len(all_cuts)} cuts, {fails} failed")
    cuts = CutSet.from_file(all_path).to_eager()
    for s, rs in split_rows.items():
        ids = {f"openvi-{r['idx']}" for r in rs}
        sub = cuts.filter(lambda c: c.id in ids).to_eager()
        sub.to_file(FBANK_DIR / f"openvi_cuts_{s}.jsonl.gz")
        print(f"{s}: {len(sub)} cuts")


def make_zipformer_manifests(out_dir: Path = FBANK_DIR / "zipformer"):
    """Bản sao manifest với transcript VIẾT HOA cho Zipformer: BPE của checkpoint gốc
    (pretrained/zipformer_vi/lang/bpe.model) được huấn luyện trên chữ hoa."""
    from lhotse import CutSet
    from lhotse.cut import Cut

    def upper(c: Cut) -> Cut:
        for s in c.supervisions:
            s.text = s.text.upper()
        return c

    out_dir.mkdir(parents=True, exist_ok=True)
    for s in ("train", "dev", "test"):
        cuts = CutSet.from_file(FBANK_DIR / f"openvi_cuts_{s}.jsonl.gz").to_eager()
        cuts.map(upper).to_file(out_dir / f"openvi_cuts_{s}.jsonl.gz")
        print(f"zipformer/{s}: {len(cuts)} cuts (uppercase)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-dev", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=24)
    p.add_argument("--skip-fbank", action="store_true")
    a = p.parse_args()
    if not (SPLIT_DIR / "train.jsonl").exists():
        make_splits(a.n_dev, a.n_test, a.seed)
    if not a.skip_fbank:
        make_fbank(a.num_workers)
        make_zipformer_manifests()
