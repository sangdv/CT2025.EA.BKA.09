"""PCM and WAV conversion helpers for streaming audio."""
from __future__ import annotations

import io
import struct

import numpy as np
import soundfile as sf

ASR_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
FRAME_MAGIC = b"TTS1"
FRAME_HEADER = struct.Struct("<4sIII")


def decode_pcm16(packet: bytes) -> np.ndarray:
    if len(packet) % 2:
        raise ValueError("PCM16 payload must contain an even number of bytes")
    if len(packet) > 128 * 1024:
        raise ValueError("PCM frame is too large")
    return np.frombuffer(packet, dtype="<i2").astype(np.float32) / 32768.0


def pcm16_bytes(samples: np.ndarray) -> bytes:
    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)
    return (np.clip(wav, -1, 1) * 32767.0).astype("<i2").tobytes()


def tts_packet(seq: int, samples: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    payload = pcm16_bytes(samples)
    return FRAME_HEADER.pack(FRAME_MAGIC, seq, sample_rate, len(payload) // 2) + payload


def wav_bytes(samples: np.ndarray, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(samples, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def join_audio(chunks: list[np.ndarray], sample_rate: int, gap_s: float = 0.12) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    gap = np.zeros(int(sample_rate * gap_s), dtype=np.float32)
    segments = []
    for idx, chunk in enumerate(chunks):
        if idx:
            segments.append(gap)
        segments.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
    return np.concatenate(segments)
