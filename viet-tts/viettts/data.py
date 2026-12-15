"""Convert a HuggingFace speech dataset or local TSV to ZipVoice-compatible TSV splits."""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import io
import json
import math
import re
from pathlib import Path

from .common import ROOT, normalized_text, partition, read_tsv, valid_text, write_tsv


def inspect_tsv(path: Path, min_sec: float, max_sec: float, check_audio: bool = True):
    import soundfile as sf

    good, rejected = [], collections.Counter()
    seen_ids = set()
    for lineno, uid, text, audio_path, times in read_tsv(path):
        if not uid or uid in seen_ids:
            rejected["missing_or_duplicate_id"] += 1
            continue
        seen_ids.add(uid)
        if not valid_text(text):
            rejected["invalid_text"] += 1
            continue
        src = Path(audio_path).expanduser()
        src = (path.parent / src).resolve() if not src.is_absolute() else src.resolve()
        if not src.is_file():
            rejected["missing_audio"] += 1
            continue
        if check_audio:
            try:
                info = sf.info(str(src))
                if info.frames == 0 or not info.samplerate:
                    rejected["invalid_audio"] += 1
                    continue
                if times:
                    start, end = map(float, times)
                    if not (0 <= start < end <= info.duration + 0.05):
                        rejected["invalid_interval"] += 1
                        continue
                    duration = end - start
                else:
                    duration = info.duration
                if not (min_sec <= duration <= max_sec):
                    rejected["bad_duration"] += 1
                    continue
            except Exception:
                rejected["unreadable_audio"] += 1
                continue
        good.append([uid, text, str(src), *times])
    return good, rejected


POOLED_SOURCES = {"common_voice_vi", "database_sa", "other", "chapter"}


def source_of(path: str) -> str:
    """Group podcast utterances by their shared source episode stem.

    Episode groups are inferred from the common filename prefix.
    """
    name = Path(str(path or "")).stem
    return re.sub(r"[_\-]?\d.*$", "", name) or "other"


def choose_splits(records, seed: int, dev_ratio: float, prefer_source: bool = True):
    """Create a deterministic, source-aware train/dev split from records.

    One record: {'row': [id,text,wav_path,...], 'group': optional str}.
    Source episodes with >=20 examples are never divided between train/dev.
    Other (pooled/unknown) rows are partitioned by normalized transcript.
    If the subset has <=1 eligible episode group, use text-based splitting
    for the whole sample rather than making the dev set empty.
    """
    from collections import Counter

    counts = Counter(rec.get("group", "other") for rec in records)
    eligible = {g for g, n in counts.items() if 20 <= n <= 400 and g.lower() not in POOLED_SOURCES}
    if len(eligible) <= 1:
        eligible = set()
    subsets = {"train": [], "dev": []}
    assigned = {"train": set(), "dev": set()}
    for rec in records:
        g = rec.get("group", "other")
        key = ("episode:" + g if prefer_source and g in eligible else "text:" + rec["row"][1])
        split = partition(key, seed=seed, dev_ratio=dev_ratio)
        subsets[split].append(rec["row"])
        if g in eligible:
            assigned[split].add(g)

    # Remove transcript overlap between the training and validation splits.
    heldout = {normalized_text(row[1]).casefold() for row in subsets["dev"]}
    before = len(subsets["train"])
    subsets["train"] = [row for row in subsets["train"]
                        if normalized_text(row[1]).casefold() not in heldout]
    return subsets, {
        "grouped_episode_count": len(eligible),
        "episode_overlap": len(assigned["train"] & assigned["dev"]),
        "removed_train_dev_text_overlap": before - len(subsets["train"]),
    }


def from_tsv(args):
    inp = args.input_tsv.resolve()
    good, rejected = inspect_tsv(inp, args.min_sec, args.max_sec, not args.skip_audio_check)
    if args.limit:
        good = good[:args.limit]
    if not good:
        raise SystemExit("Không có mẫu hợp lệ.")
    records = []
    seen_texts = set()
    for row in good:
        row[1] = row[1] if getattr(args, "keep_case", False) else row[1].lower()
        fingerprint = normalized_text(row[1]).casefold()
        if args.dedup_text and fingerprint in seen_texts:
            rejected["duplicate_transcript"] += 1
            continue
        seen_texts.add(fingerprint)
        records.append({"row": row, "group": source_of(row[2])})
    subsets, split_info = choose_splits(records, args.seed, args.dev_ratio, prefer_source=getattr(args, "source_groups", True))
    save_subsets(args.output_dir, subsets, rejected, args, "local-tsv", split_info)


def decode_hf_audio(audio):
    """Dataset Audio object compatible with datasets 3.x decoded and embedded bytes."""
    import numpy as np
    import soundfile as sf

    if isinstance(audio, dict):
        if audio.get("array") is not None:
            wav = np.asarray(audio["array"], dtype="float32")
            rate = int(audio["sampling_rate"])
        elif audio.get("bytes") is not None:
            wav, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
        elif audio.get("path") and Path(audio["path"]).is_file():
            wav, rate = sf.read(audio["path"], dtype="float32", always_2d=False)
        else:
            raise ValueError("Audio không có array/bytes/path khả dụng")
    else:
        # datasets >=4 may use torchcodec AudioDecoder and get_all_samples().
        if not hasattr(audio, "get_all_samples"):
            raise ValueError(f"Định dạng audio không hỗ trợ: {type(audio).__name__}")
        x = audio.get_all_samples()
        wav = x.data.detach().cpu().numpy()
        rate = int(x.sample_rate)
    if wav.ndim == 2:
        wav = wav.mean(axis=0 if wav.shape[0] <= 8 and wav.shape[0] < wav.shape[1] else 1)
    if wav.ndim != 1 or rate <= 0 or wav.size == 0:
        raise ValueError("Audio không hợp lệ")
    if not np.isfinite(wav).all():
        raise ValueError("Audio có NaN/Inf")
    return wav, rate


def resample_to_24k(audio, rate: int):
    import numpy as np
    from scipy.signal import resample_poly

    if rate == 24000:
        return np.asarray(audio, dtype="float32")
    div = math.gcd(rate, 24000)
    return resample_poly(audio, 24000 // div, rate // div).astype("float32")


def from_hf(args):
    """Export speech to 24k WAV, retaining source-group metadata for splitting."""
    try:
        from datasets import Audio, load_dataset, load_from_disk
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise SystemExit("Cài đặt requirements.txt trước khi chuẩn bị dữ liệu.") from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wav_root = args.output_dir / "audio"
    wav_root.mkdir(parents=True, exist_ok=True)

    if args.source == "from-disk":
        ds = load_from_disk(str(args.dataset_path.resolve()))
        if hasattr(ds, "keys"):  # DatasetDict
            ds = ds[args.split]
        ds = ds.cast_column(args.audio_column, Audio(decode=False))
        ds = ds.shuffle(seed=args.seed)
        origin = str(args.dataset_path.resolve())
    else:
        ds = load_dataset(args.dataset, split=args.split, streaming=True)
        ds = ds.cast_column(args.audio_column, Audio(decode=False))
        ds = ds.shuffle(buffer_size=args.shuffle_buffer, seed=args.seed)
        origin = args.dataset

    rejected = collections.Counter()
    seen_texts = set()
    records = []
    iterator = iter(ds)
    try:
        for index, item in enumerate(iterator):
            try:
                text = normalized_text(item[args.text_column])
                if not getattr(args, "keep_case", False):
                    text = text.lower()  # Match the pretrained Vietnamese tokenizer convention
                if not valid_text(text):
                    rejected["invalid_text"] += 1
                    continue
                fingerprint = text.casefold()
                if args.dedup_text and fingerprint in seen_texts:
                    rejected["duplicate_transcript"] += 1
                    continue
                raw_audio = item[args.audio_column]
                src_path = raw_audio.get("path", "") if isinstance(raw_audio, dict) else ""
                wav, sr = decode_hf_audio(raw_audio)
                duration = len(wav) / sr
                if not args.min_sec <= duration <= args.max_sec:
                    rejected["bad_duration"] += 1
                    continue
                if float(np.mean(np.abs(wav))) < args.min_mean_amp:
                    rejected["silent_audio"] += 1
                    continue
                uid = f"vi_{index:08d}"
                filename = wav_root / f"{uid}.wav"
                sf.write(str(filename), np.clip(resample_to_24k(wav, sr), -1.0, 1.0), 24000, subtype="PCM_16")
                records.append({"row": [uid, text, str(filename.resolve())], "group": source_of(src_path)})
                seen_texts.add(fingerprint)
                accepted = len(records)
                if accepted % 100 == 0:
                    print(f"Accepted {accepted}; rejected {sum(rejected.values())}", flush=True)
                if args.limit and accepted >= args.limit:
                    break
            except Exception as exc:
                if rejected["decode_or_io_error"] < 10:
                    print(f"Skipped HF item {index}: {exc}", flush=True)
                rejected["decode_or_io_error"] += 1
    finally:
        # Release a partially consumed Arrow/Parquet stream before interpreter shutdown.
        # Some datasets/pyarrow combinations can hang while finalizing it at process exit.
        try:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
        finally:
            del iterator
            del ds
            gc.collect()
    subsets, split_info = choose_splits(records, args.seed, args.dev_ratio, prefer_source=getattr(args, "source_groups", True))
    save_subsets(args.output_dir, subsets, rejected, args, origin, split_info)


def save_subsets(output_dir, subsets, rejected, args, source, split_info=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev"):
        if not subsets[name]:
            raise SystemExit(f"Split {name} trống; tăng --limit hoặc đổi --seed.")
        write_tsv(output_dir / f"{name}.tsv", subsets[name])
    summary = {
        "source": source, "seed": args.seed, "dev_ratio": args.dev_ratio,
        "counts": {k: len(v) for k, v in subsets.items()},
        "rejected": dict(rejected),
        "min_sec": args.min_sec, "max_sec": args.max_sec,
        "speaker_disjoint": False,
        "split_strategy": "episode-group for eligible podcast sources; transcript-hash for pooled/short groups" if getattr(args, "source_groups", True) else "transcript-hash",
        "split_diagnostics": split_info or {},
        "transcript_punctuation": "preserved",
        "note": "Episode-level grouping is applied when source metadata is available; speaker IDs are not provided.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"TSV files at: {output_dir.resolve()}")


def add_common(p):
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--min-sec", type=float, default=1.0)
    p.add_argument("--max-sec", type=float, default=20.0)
    p.add_argument("--limit", type=int, default=0, help="0 = không giới hạn")
    p.add_argument("--dev-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dedup-text", action="store_true", help="Loại bản ghi có transcript trùng hoàn toàn")
    p.add_argument("--keep-case", action="store_true", help="Không chuyển chữ thường; mặc định theo cách huấn luyện checkpoint tiếng Việt")
    p.add_argument("--source-groups", action=argparse.BooleanOptionalAction, default=True,
                   help="Giữ nguyên nhóm episode podcast khi tách train/dev (mặc định bật)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="source", required=True)
    local = sub.add_parser("from-tsv", help="Kiểm tra và chia 1 TSV có sẵn")
    add_common(local)
    local.add_argument("--input-tsv", type=Path, required=True)
    local.add_argument("--skip-audio-check", action="store_true", help="Chỉ dùng khi debug")
    hf = sub.add_parser("from-hf", help="Đọc HF streaming và xuất WAV 24 kHz + TSV")
    add_common(hf)
    hf.add_argument("--dataset", default="NamCyan/OpenViSpeech")
    hf.add_argument("--split", default="train")
    hf.add_argument("--audio-column", default="audio")
    hf.add_argument("--text-column", default="text")
    hf.add_argument("--shuffle-buffer", type=int, default=1000)
    hf.add_argument("--min-mean-amp", type=float, default=0.0001)
    disk = sub.add_parser("from-disk", help="Đọc dữ liệu tải trước bằng pull_data.py")
    add_common(disk)
    disk.add_argument("--dataset-path", type=Path, default=ROOT / "data" / "OpenViSpeech")
    disk.add_argument("--split", default="train")
    disk.add_argument("--audio-column", default="audio")
    disk.add_argument("--text-column", default="text")
    disk.add_argument("--min-mean-amp", type=float, default=0.0001)
    args = p.parse_args(argv)
    if args.min_sec <= 0 or args.max_sec < args.min_sec:
        p.error("Invalid audio duration range")
    if args.limit < 0:
        p.error("--limit không thể âm")
    if args.source in ("from-hf", "from-disk"):
        from_hf(args)
    else:
        from_tsv(args)


if __name__ == "__main__":
    main()
