#!/usr/bin/env python
import os
import torch
import datetime
from pathlib import Path
from transformers import AutoProcessor, SeamlessM4TModel

# ===== CONFIGURATION =====
OS_DEVICE_INDEX = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = OS_DEVICE_INDEX

CHECKPOINT = "/home/nam/minhndn/seamless_train/thai_s2t_seamless_04052026/checkpoint-75335"
TGT_LANG = "vie"
TARGET_SR = 16000

# VAD / Segmentation Parameters
MIN_LEN = 3     # Seconds: Merge segments shorter than this into the next
MAX_LEN = 15  # Seconds: Max duration per SRT block
THRESHOLD = 0.9 # VAD confidence

# ===== LOAD MODELS =====
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> Using device: {DEVICE}")

CHECKPOINT_PATH = Path(CHECKPOINT)
if not CHECKPOINT_PATH.exists():
    print(f"❌ Checkpoint folder not found: {CHECKPOINT}")
    exit()

try:
    processor = AutoProcessor.from_pretrained(str(CHECKPOINT_PATH))
    model = SeamlessM4TModel.from_pretrained(str(CHECKPOINT_PATH)).to(DEVICE).eval()
    print("✅ Models loaded successfully.")
except Exception as e:
    print(f"❌ Loading Error: {e}")
    exit()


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

    return wav.cpu(), ts


def refine_segments(segments, min_len=MIN_LEN, max_len=MAX_LEN):
    """
    - Split segments longer than max_len
    - Merge segments shorter than min_len into the NEXT segment
    - If a short segment is the last one, merge it into the PREVIOUS segment
    """
    # Step 1: Split segments that exceed max_len
    split_segments = []
    for seg in segments:
        start = seg['start']
        end = seg['end']
        while (end - start) > max_len:
            split_segments.append({'start': start, 'end': start + max_len})
            start += max_len
        split_segments.append({'start': start, 'end': end})

    # Step 2: Merge segments shorter than min_len into adjacent segments
    merged = []
    pending = None  # A short segment waiting to be merged forward

    for seg in split_segments:
        if pending is not None:
            # Merge pending short segment with current segment
            seg = {'start': pending['start'], 'end': seg['end']}
            pending = None

        duration = seg['end'] - seg['start']

        if duration < min_len:
            # Hold it and try to merge with the next one
            pending = seg
        else:
            merged.append(seg)

    # If the last segment is still too short, merge it backward
    if pending is not None:
        if merged:
            last = merged[-1]
            merged[-1] = {'start': last['start'], 'end': pending['end']}
        else:
            # Only one segment total and it's short — keep it anyway
            merged.append(pending)

    return merged


def format_timestamp(seconds: float) -> str:
    """Helper for SRT format: HH:MM:SS,mmm"""
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int(td.microseconds / 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe_to_srt(audio_path, output_srt):
    # 1. Run VAD to find speech
    print(">>> Running Voice Activity Detection...")
    wav_tensor, segments = run_silero_vad(audio_path, device=str(DEVICE))
    print(f">>> VAD found {len(segments)} raw segments.")

    # 2. Refine segments: split long, merge short
    refined_segments = refine_segments(segments)
    print(f">>> After refinement: {len(refined_segments)} segments to transcribe.")

    # 3. Transcribe each segment
    print(f">>> Transcribing {len(refined_segments)} segments...")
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

            # 4. Write to SRT file
            f.write(f"{i + 1}\n")
            f.write(f"{format_timestamp(entry['start'])} --> {format_timestamp(entry['end'])}\n")
            f.write(f"{text.strip()}\n\n")

            if (i + 1) % 10 == 0:
                print(f"Progress: {i+1}/{len(refined_segments)} processed.")

    print(f"\n✅ Finished! Output: {output_srt}")


if __name__ == "__main__":
    audio_file = "test2.wav"
    output_srt = "out_ep_13_2.srt"

    if os.path.exists(audio_file):
        transcribe_to_srt(audio_file, output_srt)
    else:
        print(f"❌ Error: Could not find {audio_file}")