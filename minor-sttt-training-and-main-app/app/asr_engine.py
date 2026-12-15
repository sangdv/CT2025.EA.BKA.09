"""Lõi suy luận: giọng nói tiếng dân tộc (H'Mông / Ba Na / Ê Đê) -> văn bản tiếng Việt.

Hỗ trợ hai họ mô hình đã fine-tune trên ViEthSpeech:
  - whisper  : PhoWhisper-small / PhoWhisper-medium (WhisperForConditionalGeneration)
  - seamless : SeamlessM4T-medium (SeamlessM4TForSpeechToText)

Audio dài được cắt thành các đoạn ngắn (Silero VAD nếu có, ngược lại dùng VAD năng lượng),
mỗi đoạn được dịch riêng rồi ghép lại; đồng thời sinh phụ đề SRT có mốc thời gian.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
TARGET_SR = 16000
ROOT = Path(__file__).resolve().parent.parent

# Danh mục mô hình. Đường dẫn có thể là thư mục cục bộ hoặc model id trên HuggingFace Hub.
# Ghi đè bằng biến môi trường, ví dụ: VIETH_MODEL_PHOWHISPER_MEDIUM=/data/models/pw-medium
DEFAULT_MODELS: Dict[str, Dict[str, str]] = {
    "PhoWhisper-medium (khuyến nghị)": {
        "kind": "whisper",
        "path": str(ROOT / "whisper_train" / "outputs_phowhisper_medium_vieth"),
        "env": "VIETH_MODEL_PHOWHISPER_MEDIUM",
    },
    "PhoWhisper-small (nhẹ, nhanh)": {
        "kind": "whisper",
        "path": str(ROOT / "whisper_train" / "outputs_phowhisper_small_vieth"),
        "env": "VIETH_MODEL_PHOWHISPER_SMALL",
    },
    "SeamlessM4T-medium (thử nghiệm)": {
        "kind": "seamless",
        "path": str(ROOT / "seamless_train" / "outputs_seamless_medium_vieth"),
        "env": "VIETH_MODEL_SEAMLESS_MEDIUM",
    },
}


def model_catalog() -> Dict[str, Dict[str, str]]:
    cat = {}
    for name, m in DEFAULT_MODELS.items():
        cat[name] = {"kind": m["kind"], "path": os.environ.get(m["env"], m["path"])}
    return cat


def clean_text(s: str) -> str:
    """Chuẩn hoá giống hệt lúc huấn luyện (vieth_data.clean_text)."""
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def pick_device(pref: str = "auto") -> Tuple[str, torch.dtype]:
    if pref == "auto":
        if torch.cuda.is_available():
            pref = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            pref = "mps"
        else:
            pref = "cpu"
    if pref == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif pref == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32
    return pref, dtype


# ------------------------------------------------------------------ audio I/O
def load_audio(path: str) -> np.ndarray:
    """Đọc file audio bất kỳ (wav/mp3/flac/m4a/ogg...) -> mono float32 16 kHz."""
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except Exception:
        import librosa  # dùng audioread/ffmpeg cho mp3, m4a, video...

        wav, sr = librosa.load(path, sr=None, mono=True)
    if sr != TARGET_SR:
        import librosa

        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    return np.ascontiguousarray(wav, dtype=np.float32)


def normalize_peak(wav: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.abs(wav).max()) if wav.size else 0.0
    return wav if m < 1e-6 else (wav / m * peak).astype(np.float32)


# ------------------------------------------------------------------ segmentation
@dataclass
class Segment:
    start: float  # giây
    end: float
    text: str = ""

    @property
    def dur(self) -> float:
        return self.end - self.start


def _silero_timestamps(wav: np.ndarray, threshold: float) -> Optional[List[Tuple[float, float]]]:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except Exception:
        return None
    model = load_silero_vad()
    ts = get_speech_timestamps(
        torch.from_numpy(wav), model, sampling_rate=TARGET_SR, threshold=threshold,
        min_speech_duration_ms=250, min_silence_duration_ms=400, speech_pad_ms=150,
    )
    return [(t["start"] / TARGET_SR, t["end"] / TARGET_SR) for t in ts]


def _energy_timestamps(wav: np.ndarray, frame_ms: int = 30, min_sil_ms: int = 400) -> List[Tuple[float, float]]:
    """VAD dự phòng theo năng lượng: ngưỡng thích nghi = phân vị 20% + 6 dB."""
    hop = int(TARGET_SR * frame_ms / 1000)
    n = len(wav) // hop
    if n == 0:
        return [(0.0, len(wav) / TARGET_SR)] if len(wav) else []
    frames = wav[: n * hop].reshape(n, hop)
    db = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
    thr = max(np.percentile(db, 20) + 6.0, db.max() - 45.0)
    voiced = db > thr
    out, start, sil = [], None, 0
    min_sil = max(1, min_sil_ms // frame_ms)
    for i, v in enumerate(voiced):
        if v:
            start = i if start is None else start
            sil = 0
        elif start is not None:
            sil += 1
            if sil >= min_sil:
                out.append((start * hop / TARGET_SR, (i - sil + 1) * hop / TARGET_SR))
                start, sil = None, 0
    if start is not None:
        out.append((start * hop / TARGET_SR, n * hop / TARGET_SR))
    return out


def _quietest_point(wav: np.ndarray, lo: float, hi: float, win_ms: int = 50) -> float:
    """Thời điểm (giây) có năng lượng thấp nhất trong khoảng [lo, hi]."""
    a, b = int(lo * TARGET_SR), min(int(hi * TARGET_SR), len(wav))
    hop = int(TARGET_SR * win_ms / 1000)
    n = (b - a) // hop
    if n < 2:
        return hi
    e = (wav[a:a + n * hop].reshape(n, hop) ** 2).mean(axis=1)
    return (a + int(np.argmin(e)) * hop + hop // 2) / TARGET_SR


def segment_audio(wav: np.ndarray, min_len: float = 2.0, max_len: float = 20.0,
                  threshold: float = 0.5, use_silero: bool = True) -> Tuple[List[Segment], str]:
    """Trả về danh sách đoạn (<= max_len giây) và tên phương pháp VAD đã dùng."""
    total = len(wav) / TARGET_SR
    if total <= max_len:
        return [Segment(0.0, total)], "không cắt (audio ngắn)"
    ts, method = None, "năng lượng"
    if use_silero:
        ts = _silero_timestamps(wav, threshold)
        if ts is not None:
            method = "Silero VAD"
    if ts is None:
        ts = _energy_timestamps(wav)
    if not ts:
        ts = [(0.0, total)]

    # 1) gộp các đoạn nói gần nhau miễn tổng không vượt max_len
    merged: List[List[float]] = []
    for s, e in ts:
        if merged and e - merged[-1][0] <= max_len and s - merged[-1][1] < 1.0:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    # 2) cắt đoạn dài hơn max_len tại điểm năng lượng thấp nhất (thường là chỗ ngắt hơi)
    split: List[Segment] = []
    for s, e in merged:
        while e - s > max_len:
            cut = _quietest_point(wav, s + 0.5 * max_len, s + max_len)
            split.append(Segment(s, cut))
            s = cut
        split.append(Segment(s, e))
    # 3) đoạn quá ngắn gộp vào đoạn trước (nếu không vượt max_len) hoặc giữ nguyên
    out: List[Segment] = []
    for seg in split:
        if seg.dur < min_len and out and seg.end - out[-1].start <= max_len:
            out[-1].end = seg.end
        else:
            out.append(seg)
    return out, method


# ------------------------------------------------------------------ SRT
def fmt_ts(sec: float) -> str:
    td = _dt.timedelta(seconds=max(0.0, sec))
    total = int(td.total_seconds())
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d},{td.microseconds // 1000:03d}"


def to_srt(segments: List[Segment]) -> str:
    blocks = []
    for i, s in enumerate([x for x in segments if x.text], 1):
        blocks.append(f"{i}\n{fmt_ts(s.start)} --> {fmt_ts(s.end)}\n{s.text}\n")
    return "\n".join(blocks)


# ------------------------------------------------------------------ models
@dataclass
class DecodeOptions:
    num_beams: int = 1
    max_new_tokens: int = 225
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0


@dataclass
class LoadedModel:
    name: str
    kind: str
    path: str
    device: str
    dtype: torch.dtype
    model: torch.nn.Module
    processor: object
    n_params_m: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @torch.inference_mode()
    def transcribe_batch(self, wavs: List[np.ndarray], opt: DecodeOptions) -> List[str]:
        gen = dict(num_beams=opt.num_beams, max_new_tokens=opt.max_new_tokens)
        if opt.repetition_penalty and opt.repetition_penalty != 1.0:
            gen["repetition_penalty"] = opt.repetition_penalty
        if opt.no_repeat_ngram_size:
            gen["no_repeat_ngram_size"] = opt.no_repeat_ngram_size
        if self.kind == "whisper":
            feats = self.processor.feature_extractor(wavs, sampling_rate=TARGET_SR, return_tensors="pt")
            x = feats.input_features.to(self.device, self.dtype)
            out = self.model.generate(x, language="vi", task="transcribe", **gen)
            texts = self.processor.batch_decode(out, skip_special_tokens=True)
        else:
            x = self.processor(audio=wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
            x = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                 for k, v in x.items()}
            out = self.model.generate(**x, tgt_lang="vie", **gen)
            seq = out.sequences if hasattr(out, "sequences") else out
            texts = self.processor.batch_decode(seq, skip_special_tokens=True)
        return [clean_text(t) for t in texts]


class ModelManager:
    """Nạp mô hình theo yêu cầu và giữ trong bộ nhớ (cache) để các lần gọi sau nhanh hơn."""

    def __init__(self, device: str = "auto", max_cached: int = 1):
        self.device, self.dtype = pick_device(device)
        self.max_cached = max_cached
        self._cache: Dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> LoadedModel:
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            cat = model_catalog()
            if name not in cat:
                raise KeyError(f"Không có mô hình '{name}'")
            spec = cat[name]
            while len(self._cache) >= self.max_cached:  # giải phóng mô hình cũ để tiết kiệm VRAM
                old = self._cache.pop(next(iter(self._cache)))
                del old
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            lm = self._load(name, spec["kind"], spec["path"])
            self._cache[name] = lm
            return lm

    def _load(self, name: str, kind: str, path: str) -> LoadedModel:
        if kind == "whisper":
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            proc = WhisperProcessor.from_pretrained(path)
            model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=self.dtype)
            model.generation_config.forced_decoder_ids = None
        elif kind == "seamless":
            from transformers import SeamlessM4TForSpeechToText, SeamlessM4TProcessor

            proc = SeamlessM4TProcessor.from_pretrained(path)
            model = SeamlessM4TForSpeechToText.from_pretrained(path, torch_dtype=self.dtype)
        else:
            raise ValueError(kind)
        model = model.to(self.device).eval()
        n = sum(p.numel() for p in model.parameters()) / 1e6
        return LoadedModel(name, kind, path, self.device, self.dtype, model, proc, round(n, 1))


# ------------------------------------------------------------------ pipeline
@dataclass
class Result:
    text: str
    segments: List[Segment]
    srt: str
    audio_sec: float
    elapsed_sec: float
    vad_method: str
    model_name: str

    @property
    def rtf(self) -> float:
        return self.elapsed_sec / max(self.audio_sec, 1e-6)


def transcribe(manager: ModelManager, model_name: str, wav: np.ndarray, opt: DecodeOptions,
               max_len: float = 20.0, min_len: float = 2.0, vad_threshold: float = 0.5,
               batch_size: int = 8, use_silero: bool = True,
               progress: Optional[Callable[[float, str], None]] = None) -> Result:
    t0 = time.time()
    lm = manager.get(model_name)
    wav = normalize_peak(wav)
    segs, method = segment_audio(wav, min_len=min_len, max_len=max_len,
                                 threshold=vad_threshold, use_silero=use_silero)
    with lm.lock:
        for i in range(0, len(segs), batch_size):
            part = segs[i:i + batch_size]
            chunks = [wav[int(s.start * TARGET_SR):int(s.end * TARGET_SR)] for s in part]
            for s, t in zip(part, lm.transcribe_batch(chunks, opt)):
                s.text = t
            if progress:
                done = min(i + batch_size, len(segs))
                progress(done / len(segs), f"Đã xử lý {done}/{len(segs)} đoạn")
    text = " ".join(s.text for s in segs if s.text).strip()
    return Result(text, segs, to_srt(segs), len(wav) / TARGET_SR, time.time() - t0, method, model_name)
