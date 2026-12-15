"""Kiểm thử đơn vị chạy trên CPU, không cần dữ liệu hay trọng số.

  python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import asr_engine as ae  # noqa: E402
import vieth_data  # noqa: E402

SR = ae.TARGET_SR


def speech(seconds):
    t = np.arange(int(SR * seconds)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(SR * seconds), np.float32)


class FakeModel:
    kind = "whisper"

    def __init__(self):
        import threading
        self.lock, self.batches = threading.Lock(), []

    def transcribe_batch(self, wavs, opt):
        self.batches.append(len(wavs))
        return [f"đoạn {len(w) / SR:.1f}" for w in wavs]


class FakeManager:
    def __init__(self):
        self.model = FakeModel()

    def get(self, name):
        return self.model


def test_clean_text_same_in_training_and_app():
    for s in ["Xin  CHÀO , các bạn !", "á b", "Năm 2026 : tốt ."]:
        assert ae.clean_text(s) == vieth_data.clean_text(s)
    assert ae.clean_text("Xin  CHÀO , các bạn !") == "xin chào, các bạn!"


def test_srt_format():
    assert ae.fmt_ts(3661.5) == "01:01:01,500"
    srt = ae.to_srt([ae.Segment(0, 1.5, "một"), ae.Segment(2, 3, ""), ae.Segment(3, 4, "hai")])
    assert srt == "1\n00:00:00,000 --> 00:00:01,500\nmột\n\n2\n00:00:03,000 --> 00:00:04,000\nhai\n"


def test_short_audio_is_not_split():
    segs, _ = ae.segment_audio(speech(5), use_silero=False)
    assert [(s.start, s.end) for s in segs] == [(0.0, 5.0)]


@pytest.mark.parametrize("max_len", [8.0, 20.0])
def test_long_audio_segments_are_bounded_and_ordered(max_len):
    wav = np.concatenate([np.concatenate([speech(6), silence(1.5)]) for _ in range(8)])
    segs, method = ae.segment_audio(wav, max_len=max_len, use_silero=False)
    assert method == "năng lượng"
    assert all(s.dur <= max_len + 1e-6 for s in segs)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(segs, segs[1:]))


def test_cut_at_quietest_point():
    wav = np.concatenate([speech(12), silence(0.2), speech(12)])     # ngắt hơi ngắn ở giây 12
    segs, _ = ae.segment_audio(wav, max_len=20, use_silero=False)
    assert segs[0].end == pytest.approx(12.1, abs=0.15)


def test_pipeline_batches_and_reports():
    wav = np.concatenate([np.concatenate([speech(6), silence(1.5)]) for _ in range(10)])
    mgr, seen = FakeManager(), []
    r = ae.transcribe(mgr, "x", wav, ae.DecodeOptions(), max_len=8, batch_size=4, use_silero=False,
                      progress=lambda f, m: seen.append(f))
    assert len(r.segments) == 10 and mgr.model.batches == [4, 4, 2]
    assert seen[-1] == 1.0 and r.audio_sec == pytest.approx(75.0) and r.srt.count("-->") == 10


def test_model_path_override(monkeypatch):
    monkeypatch.setenv("VIETH_MODEL_PHOWHISPER_SMALL", "/x/small")
    assert ae.model_catalog()["PhoWhisper-small (nhẹ, nhanh)"]["path"] == "/x/small"
    with pytest.raises(KeyError):
        ae.ModelManager(device="cpu").get("không có")


def test_cpu_uses_float32():
    assert ae.pick_device("cpu") == ("cpu", torch.float32)
