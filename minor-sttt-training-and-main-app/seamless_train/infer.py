#!/usr/bin/env python
import os
import torch
import datetime
import random
import gc
from pathlib import Path
from transformers import AutoProcessor, SeamlessM4TModel

# ===== CONFIGURATION =====
OS_DEVICE_INDEX = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = OS_DEVICE_INDEX

# Folder chứa 10 checkpoints
CHECKPOINTS_ROOT = "/home/nam/minhndn/seamless_train/dao_s2t_seamless_04052026"
CHECKPOINT_NAMES = [
    "checkpoint-87549",
    "checkpoint-95508",
    "checkpoint-103467",
    "checkpoint-111426",
    "checkpoint-119385",
    "checkpoint-127344",
    "checkpoint-135303",
    "checkpoint-143262",
    "checkpoint-151221",
    "checkpoint-159180",
]

# Folder chứa audio nguồn
AUDIO_ROOT = "/home/nam/hung/download/data_from_drive/LSTV/audios"

# Folder output - tất cả 100 file SRT lưu chung 1 chỗ
OUTPUT_DIR = "srt_compare_10ckpt"

# Số audio random
NUM_AUDIOS = 10
RANDOM_SEED = 42  # để reproducible

TGT_LANG = "vie"
TARGET_SR = 16000

# VAD / Segmentation Parameters
MIN_LEN = 3
MAX_LEN = 15
THRESHOLD = 0.9

# Audio extensions hợp lệ
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mkv", ".webm", ".aac"}

# ===== SETUP =====
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> Using device: {DEVICE}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f">>> Output directory: {OUTPUT_DIR}")


def run_silero_vad(wav_path: str, device: str = "cuda"):
    """VAD Logic using Silero"""
    vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', verbose=False)
    (get_speech_timestamps, _, read_audio, _, _) = utils

    vad_model = vad_model.to(device)
    wav = read_audio(wav_path, sampling_rate=TARGET_SR).to(device)

    ts = get_speech_timestamps(
        wav, vad_model, sampling_rate=TARGET_SR,
        threshold=THRESHOLD,
        min_speech_duration_ms=int(MIN_LEN * 1000),
        min_silence_duration_ms=500,
        speech_pad_ms=100
    )

    for t in ts:
        t["start"] = t["start"] / TARGET_SR
        t["end"] = t["end"] / TARGET_SR

    # Cleanup VAD model
    del vad_model
    torch.cuda.empty_cache()

    return wav.cpu(), ts


def refine_segments(segments, min_len=MIN_LEN, max_len=MAX_LEN):
    """Split long, merge short segments"""
    split_segments = []
    for seg in segments:
        start = seg['start']
        end = seg['end']
        while (end - start) > max_len:
            split_segments.append({'start': start, 'end': start + max_len})
            start += max_len
        split_segments.append({'start': start, 'end': end})

    merged = []
    pending = None

    for seg in split_segments:
        if pending is not None:
            seg = {'start': pending['start'], 'end': seg['end']}
            pending = None

        duration = seg['end'] - seg['start']

        if duration < min_len:
            pending = seg
        else:
            merged.append(seg)

    if pending is not None:
        if merged:
            last = merged[-1]
            merged[-1] = {'start': last['start'], 'end': pending['end']}
        else:
            merged.append(pending)

    return merged


def format_timestamp(seconds: float) -> str:
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int(td.microseconds / 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe_segments(model, processor, wav_tensor, refined_segments, output_srt):
    """Transcribe các segment đã refine với 1 model và lưu SRT"""
    with open(output_srt, "w", encoding="utf-8") as f:
        for i, entry in enumerate(refined_segments):
            start_idx = int(entry['start'] * TARGET_SR)
            end_idx = int(entry['end'] * TARGET_SR)
            chunk = wav_tensor[start_idx:end_idx].numpy()

            inputs = processor(audios=[chunk], sampling_rate=TARGET_SR, return_tensors="pt").to(DEVICE)

            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    tgt_lang=TGT_LANG,
                    generate_speech=False,
                    no_repeat_ngram_size=4,
                    repetition_penalty=1.5
                )

            text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]

            f.write(f"{i + 1}\n")
            f.write(f"{format_timestamp(entry['start'])} --> {format_timestamp(entry['end'])}\n")
            f.write(f"{text.strip()}\n\n")

            if (i + 1) % 20 == 0:
                print(f"      Progress: {i+1}/{len(refined_segments)}")


def pick_random_audios(audio_root: str, n: int, seed: int):
    """Random n audio files từ folder"""
    root = Path(audio_root)
    if not root.exists():
        raise FileNotFoundError(f"Audio folder không tồn tại: {audio_root}")

    all_audios = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]

    if len(all_audios) == 0:
        raise RuntimeError(f"Không tìm thấy file audio nào trong {audio_root}")

    print(f">>> Tìm thấy {len(all_audios)} audio trong folder")

    random.seed(seed)
    n_pick = min(n, len(all_audios))
    picked = random.sample(all_audios, n_pick)
    return picked


def main():
    # 1. Random chọn 10 audio
    audio_files = pick_random_audios(AUDIO_ROOT, NUM_AUDIOS, RANDOM_SEED)
    print(f">>> Đã chọn {len(audio_files)} audio:")
    for a in audio_files:
        print(f"   - {a.name}")

    # 2. Chạy VAD trước cho từng audio (chỉ 1 lần / audio, dùng chung cho 10 ckpt)
    print("\n" + "="*60)
    print(">>> STEP 1: Run VAD for all audios (once per audio)")
    print("="*60)
    audio_cache = {}  # {audio_path: (wav_tensor, refined_segments)}
    for audio_path in audio_files:
        print(f"\n>>> VAD: {audio_path.name}")
        try:
            wav_tensor, segments = run_silero_vad(str(audio_path), device=str(DEVICE))
            refined = refine_segments(segments)
            print(f"    Found {len(segments)} raw -> {len(refined)} refined segments")
            audio_cache[str(audio_path)] = (wav_tensor, refined)
        except Exception as e:
            print(f"    ❌ VAD lỗi: {e}")
            continue

    # 3. Lặp qua từng checkpoint, transcribe tất cả audio
    print("\n" + "="*60)
    print(">>> STEP 2: Transcribe with each checkpoint")
    print("="*60)

    for ckpt_idx, ckpt_name in enumerate(CHECKPOINT_NAMES, 1):
        ckpt_path = Path(CHECKPOINTS_ROOT) / ckpt_name

        print(f"\n[{ckpt_idx}/{len(CHECKPOINT_NAMES)}] Loading: {ckpt_name}")

        if not ckpt_path.exists():
            print(f"    ❌ Checkpoint không tồn tại, skip: {ckpt_path}")
            continue

        try:
            processor = AutoProcessor.from_pretrained(str(ckpt_path))
            model = SeamlessM4TModel.from_pretrained(str(ckpt_path)).to(DEVICE).eval()
            print(f"    ✅ Loaded {ckpt_name}")
        except Exception as e:
            print(f"    ❌ Load lỗi: {e}")
            continue

        # Transcribe tất cả audio với checkpoint này
        for audio_path in audio_files:
            key = str(audio_path)
            if key not in audio_cache:
                print(f"    ⏭️  Skip {audio_path.name} (không có VAD cache)")
                continue

            wav_tensor, refined = audio_cache[key]

            # Tên file output: {audio_name}__{checkpoint_name}.srt
            audio_stem = audio_path.stem
            output_srt = Path(OUTPUT_DIR) / f"{audio_stem}__{ckpt_name}.srt"

            print(f"    >>> Transcribe: {audio_path.name} -> {output_srt.name}")
            try:
                transcribe_segments(model, processor, wav_tensor, refined, str(output_srt))
            except Exception as e:
                print(f"        ❌ Transcribe lỗi: {e}")
                continue

        # Cleanup model trước khi load checkpoint kế tiếp
        del model
        del processor
        gc.collect()
        torch.cuda.empty_cache()
        print(f"    🧹 Đã giải phóng VRAM cho checkpoint kế tiếp")

    print("\n" + "="*60)
    print(f"✅ HOÀN TẤT! Tất cả output trong: {OUTPUT_DIR}")
    print(f"   Dự kiến: {len(audio_files)} audios × {len(CHECKPOINT_NAMES)} checkpoints = {len(audio_files)*len(CHECKPOINT_NAMES)} files")
    print("="*60)


if __name__ == "__main__":
    main()