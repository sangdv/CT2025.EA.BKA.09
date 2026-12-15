"""Suy luận ASR tiếng Việt: Zipformer (icefall) và PhoWhisper (Hugging Face).

- ZipformerASR / WhisperASR: nhận dạng theo batch các đoạn audio (16 kHz, mono, float32).
- StreamingRecognizer: nhận audio theo từng chunk (micro, luồng mạng...), trả về kết quả
  tạm thời (partial) và kết quả chốt (final) theo thời gian thực.
- transcribe_long(): nhận dạng file dài bằng cách cắt đoạn theo khoảng lặng.

Streaming ở đây là *streaming theo đoạn*: VAD năng lượng phát hiện điểm ngắt (khoảng lặng),
mỗi đoạn được giải mã khi kết thúc (final); trong lúc nói, đoạn hiện tại được giải mã lại định kỳ
để hiển thị kết quả tạm thời (partial). Cách này dùng được với mô hình non-causal đã fine-tune
(causal=False). Độ trễ của kết quả chốt ≈ min_silence sau khi người nói ngừng.
"""
from __future__ import annotations

import collections
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent  # gốc repo (chứa ./icefall)
SR = 16000
LOG_EPS = float(np.log(1e-10))  # giá trị pad fbank giống icefall


def setup_icefall() -> Path:
    """Thêm icefall và recipe zipformer gốc vào sys.path (ICEFALL_DIR hoặc ./icefall)."""
    ice = Path(os.environ.get("ICEFALL_DIR", REPO / "icefall")).resolve()
    rec = ice / "egs" / "librispeech" / "ASR" / "zipformer"
    if not rec.is_dir():
        raise RuntimeError(f"Không tìm thấy icefall tại {ice}. Clone icefall vào ./icefall "
                           "hoặc đặt biến môi trường ICEFALL_DIR.")
    for p in (str(ice), str(rec)):
        if p not in sys.path:
            sys.path.insert(1, p)
    return ice


# ----------------------------------------------------------------------------- audio
def load_audio(path: str | Path) -> np.ndarray:
    """Đọc file audio bất kỳ (wav/flac/mp3/...) -> mono float32 16 kHz."""
    import soundfile as sf

    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except Exception:
        import librosa

        wav, sr = librosa.load(str(path), sr=None, mono=True)
    return to_16k(wav, sr)


def to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Chuẩn hoá mảng audio (int16/int32/float, mono/stereo) về float32 16 kHz mono."""
    wav = np.asarray(wav)
    if wav.ndim == 2:  # (n, ch)
        wav = wav.mean(axis=1) if wav.shape[1] <= 8 else wav.mean(axis=0)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
    wav = wav.astype(np.float32)
    if sr != SR and len(wav):
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR).astype(np.float32)
    return wav


# ----------------------------------------------------------------------------- models
class ZipformerASR:
    """Zipformer transducer. model_dir chứa model.pt, bpe.model (tạo bởi export_zipformer.py)."""

    name = "zipformer"
    max_segment = 15.0  # giây; mô hình được fine-tune trên câu ≤ 20 s

    def __init__(self, model_dir: str | Path, device: str = "cuda",
                 decoding: str = "modified_beam_search", beam: int = 4):
        setup_icefall()
        import argparse

        import sentencepiece as spm
        from icefall.utils import AttributeDict
        from lhotse import Fbank, FbankConfig
        from train import add_model_arguments, get_model, get_params

        model_dir = Path(model_dir)
        ckpt = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        params = get_params()
        params.update(vars(parser.parse_args([])))
        params.update(ckpt["params"])
        self.params = AttributeDict(params)

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(model_dir / "bpe.model"))
        self.params.blank_id = self.sp.piece_to_id("<blk>")
        self.params.vocab_size = self.sp.get_piece_size()

        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        model = get_model(self.params)
        model.load_state_dict(ckpt["model"], strict=True)
        self.model = model.to(self.device).eval()
        self.num_params = sum(p.numel() for p in model.parameters())
        self.fbank = Fbank(FbankConfig(num_mel_bins=80))  # giống prepare_data.py
        self.decoding, self.beam = decoding, beam

    @torch.inference_mode()
    def transcribe_batch(self, wavs: list[np.ndarray], decoding: str | None = None) -> list[str]:
        from beam_search import greedy_search_batch, modified_beam_search

        out = [""] * len(wavs)
        keep = [i for i, w in enumerate(wavs) if len(w) >= int(0.2 * SR)]  # quá ngắn -> rỗng
        if not keep:
            return out
        feats = [torch.from_numpy(self.fbank.extract(wavs[i], SR)) for i in keep]
        lens = torch.tensor([f.shape[0] for f in feats])
        x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True, padding_value=LOG_EPS)
        enc, enc_lens = self.model.forward_encoder(x.to(self.device), lens.to(self.device))
        method = decoding or self.decoding
        if method == "greedy_search":
            hyps = greedy_search_batch(self.model, enc, enc_lens)
        elif method == "modified_beam_search":
            hyps = modified_beam_search(self.model, enc, enc_lens, beam=self.beam)
        else:
            raise ValueError(f"decoding không hỗ trợ: {method}")
        for i, h in zip(keep, hyps):
            out[i] = self.sp.decode(h).lower().strip()  # BPE gốc viết hoa
        return out


class WhisperASR:
    """PhoWhisper (gốc hoặc đã fine-tune), sinh văn bản tiếng Việt."""

    name = "whisper"
    max_segment = 28.0  # Whisper xử lý cửa sổ 30 s

    def __init__(self, model: str, device: str = "cuda", num_beams: int = 1):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()
        self.dtype, self.num_beams = dtype, num_beams
        self.num_params = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def transcribe_batch(self, wavs: list[np.ndarray], decoding: str | None = None) -> list[str]:
        out = [""] * len(wavs)
        keep = [i for i, w in enumerate(wavs) if len(w) >= int(0.2 * SR)]
        if not keep:
            return out
        feats = self.proc.feature_extractor([wavs[i] for i in keep], sampling_rate=SR,
                                            return_tensors="pt").input_features
        ids = self.model.generate(feats.to(self.device, self.dtype), language="vi", task="transcribe",
                                  num_beams=self.num_beams, max_new_tokens=225)
        for i, t in zip(keep, self.proc.batch_decode(ids, skip_special_tokens=True)):
            out[i] = t.strip()
        return out


# ----------------------------------------------------------------------------- streaming
@dataclass
class Segment:
    start: float  # giây, tính từ đầu luồng
    end: float
    text: str


@dataclass
class Event:
    kind: str  # "partial" | "final"
    segment: Segment
    compute_ms: float = 0.0


@dataclass
class StreamConfig:
    partial_every: float = 0.5   # giải mã tạm thời mỗi bao nhiêu giây audio mới
    min_silence: float = 0.5     # khoảng lặng để chốt đoạn
    max_segment: float | None = None  # mặc định theo mô hình
    pad: float = 0.2             # giữ lại bao nhiêu giây lặng ở hai đầu đoạn
    min_speech: float = 0.25     # đoạn có tiếng nói ngắn hơn -> coi là nhiễu
    snr_db: float = 6.0          # ngưỡng tiếng nói = nền ồn + snr_db (chọn trên dev)
    min_db: float = -55.0        # và không thấp hơn mức tuyệt đối này (dBFS)
    partial_decoding: str = "greedy_search"
    final_decoding: str | None = None  # None = mặc định của mô hình


class StreamingRecognizer:
    """Nhận audio theo chunk bất kỳ, phát Event partial/final.

    s = StreamingRecognizer(asr)
    for chunk in source:            # float32 16 kHz
        for ev in s.accept(chunk): ...
    for ev in s.flush(): ...        # kết thúc luồng
    """

    FRAME = 0.02  # VAD theo khung 20 ms

    def __init__(self, asr, cfg: StreamConfig | None = None):
        self.asr, self.cfg = asr, cfg or StreamConfig()
        self.hop = int(self.FRAME * SR)
        f = lambda sec: max(1, int(round(sec / self.FRAME)))
        self.pad_f, self.sil_f, self.speech_f = f(self.cfg.pad), f(self.cfg.min_silence), f(self.cfg.min_speech)
        self.max_f = f(self.cfg.max_segment or asr.max_segment)
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.t0 = 0                       # chỉ số mẫu tuyệt đối của buf[0]
        self.db = np.zeros(0, np.float32)  # dB từng khung của buf
        self.hist = collections.deque(maxlen=int(10 / self.FRAME))  # 10 s gần nhất cho nền ồn
        self.since_partial = 0
        self.partial = ""
        self.finals: list[Segment] = []
        self.total = 0

    # --- public
    def accept(self, wav: np.ndarray) -> list[Event]:
        wav = np.asarray(wav, np.float32)
        self.buf = np.concatenate([self.buf, wav])
        self.total += len(wav)
        self.since_partial += len(wav)
        n_new = len(self.buf) // self.hop - len(self.db)
        if n_new > 0:
            seg = self.buf[len(self.db) * self.hop:(len(self.db) + n_new) * self.hop].reshape(n_new, self.hop)
            d = 10 * np.log10(np.mean(seg.astype(np.float64) ** 2, axis=1) + 1e-10)
            self.db = np.concatenate([self.db, d.astype(np.float32)])
            self.hist.extend(d.tolist())
        return self._process(final=False)

    def flush(self) -> list[Event]:
        return self._process(final=True)

    @property
    def text(self) -> str:
        """Toàn bộ văn bản đã chốt + phần tạm thời hiện tại."""
        return " ".join([s.text for s in self.finals] + ([self.partial] if self.partial else []))

    # --- internal
    def _speech(self) -> np.ndarray:
        floor = np.percentile(np.fromiter(self.hist, np.float32), 10) if self.hist else -100.0
        return self.db > max(floor + self.cfg.snr_db, self.cfg.min_db)

    def _drop(self, frames: int):
        self.buf = self.buf[frames * self.hop:]
        self.db = self.db[frames:]
        self.t0 += frames * self.hop

    def _seg(self, frames: int) -> Segment:
        return Segment(self.t0 / SR, (self.t0 + frames * self.hop) / SR, "")

    def _finalize(self, frames: int, events: list):
        t = time.perf_counter()
        seg = self._seg(frames)
        seg.text = self.asr.transcribe_batch([self.buf[:frames * self.hop]], self.cfg.final_decoding)[0]
        if seg.text:
            self.finals.append(seg)
            events.append(Event("final", seg, 1000 * (time.perf_counter() - t)))
        self._drop(frames)
        self.partial, self.since_partial = "", 0

    def _process(self, final: bool) -> list[Event]:
        events: list[Event] = []
        while len(self.db):
            sp = self._speech()
            idx = np.flatnonzero(sp)
            if idx.size == 0:  # toàn lặng: chỉ giữ lại pad cuối
                self._drop(max(0, len(self.db) - self.pad_f))
                break
            first, last, n = idx[0], idx[-1], len(self.db)
            if first > self.pad_f:  # bỏ lặng đầu đoạn
                self._drop(first - self.pad_f)
                continue
            if n - 1 - last >= self.sil_f or final:  # đã ngừng nói (hoặc hết luồng) -> chốt
                cut = min(n, last + 1 + self.pad_f)
                if cut <= self.max_f:
                    if sp[:cut].sum() < self.speech_f:  # tiếng động ngắn, không phải lời nói
                        self._drop(cut)
                    else:
                        self._finalize(cut, events)
                    continue
            if n >= self.max_f:  # đoạn quá dài -> cắt tại khung yên nhất ở 40% cuối
                lo = int(self.max_f * 0.6)
                smooth = np.convolve(self.db[lo:self.max_f], np.ones(5) / 5, mode="same")
                self._finalize(lo + int(np.argmin(smooth)) + 1, events)
                continue
            break
        if final:  # phần dư (nếu có) không còn tiếng nói
            self.buf, self.db, self.partial = self.buf[:0], self.db[:0], ""
        elif self.since_partial >= self.cfg.partial_every * SR and len(self.db) and self._speech().any():
            t = time.perf_counter()
            text = self.asr.transcribe_batch([self.buf], self.cfg.partial_decoding)[0]
            self.since_partial = 0
            if text and text != self.partial:
                self.partial = text
                events.append(Event("partial", Segment(self.t0 / SR, self.total / SR, text),
                                    1000 * (time.perf_counter() - t)))
        return events


def transcribe_long(asr, wav: np.ndarray, cfg: StreamConfig | None = None,
                    decoding: str | None = None) -> list[Segment]:
    """Nhận dạng audio dài: cắt theo khoảng lặng (≤ max_segment), giải mã từng đoạn."""
    if len(wav) <= asr.max_segment * SR:
        text = asr.transcribe_batch([wav], decoding)[0]
        return [Segment(0.0, len(wav) / SR, text)] if text else []
    cfg = cfg or StreamConfig()
    cfg.partial_every = float("inf")
    cfg.final_decoding = decoding or cfg.final_decoding
    s = StreamingRecognizer(asr, cfg)
    step = 10 * SR
    for i in range(0, len(wav), step):
        s.accept(wav[i:i + step])
    s.flush()
    return s.finals


def load_model(spec: str, device: str = "cuda", decoding: str = "modified_beam_search", beam: int = 4):
    """spec: thư mục Zipformer đã export (có model.pt) hoặc tên/đường dẫn mô hình Whisper.
    decoding/beam chỉ áp dụng cho Zipformer (Whisper dùng greedy)."""
    if (Path(spec) / "model.pt").exists():
        return ZipformerASR(spec, device=device, decoding=decoding, beam=beam)
    return WhisperASR(spec, device=device)
