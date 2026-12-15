"""Kiểm thử đơn vị chạy trên CPU, không cần dữ liệu, checkpoint hay icefall.

  python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "infer")]

from asr_common import canon_tone, normalize_hyp, num2words_vi, wer_cer  # noqa: E402
from prepare_data import normalize_text, source_of  # noqa: E402


@pytest.mark.parametrize("n, text", [
    (0, "không"), (15, "mười lăm"), (21, "hai mươi mốt"), (24, "hai mươi tư"), (25, "hai mươi lăm"),
    (105, "một trăm linh năm"), (2020, "hai nghìn không trăm hai mươi"),
    (1500000, "một triệu năm trăm nghìn"),
])
def test_num2words(n, text):
    assert num2words_vi(n) == text


def test_normalize_text():
    assert normalize_text("Xin chào, VIỆT  Nam!") == "xin chào việt nam"
    assert normalize_text("á") == "á"          # NFD -> NFC
    assert normalize_text("xin <unk> chào") == ""         # nhãn không đầy đủ bị loại


def test_normalize_hyp():
    assert normalize_hyp("Tăng 95% so với 1.500.000.") == \
        "tăng chín mươi lăm phần trăm so với một triệu năm trăm nghìn"
    assert normalize_hyp("0123456789012") == "không một hai ba bốn năm sáu bảy tám chín không một hai"


def test_canon_tone():
    assert canon_tone("hoà khoẻ thuý") == "hòa khỏe thúy"
    assert canon_tone("quý") == "quý"


def test_wer_cer():
    assert wer_cer(["hoà bình"], ["hòa bình"]) == (0, 0)
    w, _ = wer_cer(["một hai ba bốn"], ["một hai ba năm"])
    assert w == pytest.approx(25.0)
    assert wer_cer(["một hai"], [""])[0] == pytest.approx(100.0)   # giả thuyết rỗng


def test_source_of_groups_episode():
    assert source_of("x/podcastA_0001.wav") == source_of("x/podcastA_0150.wav") == "podcastA"


class FakeASR:
    """Mô hình giả: trả về thời lượng đoạn, để kiểm tra riêng logic phân đoạn."""
    max_segment = 15.0

    def transcribe_batch(self, wavs, decoding=None):
        return [f"{len(w) / 16000:.2f}" for w in wavs]


def _speech(seconds):
    """Âm 220 Hz có nhịp 4 Hz như âm tiết, nên có các khe yên ngắn giống lời nói thật."""
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) * np.abs(np.sin(2 * np.pi * 2 * t)) ** 2).astype(np.float32)


def _run(wav, chunk=5120):
    from inference import StreamingRecognizer
    s, events = StreamingRecognizer(FakeASR()), []
    for i in range(0, len(wav), chunk):
        events += s.accept(wav[i:i + chunk])
    return events + s.flush()


def test_streaming_splits_on_silence():
    noise = np.random.default_rng(0).normal(0, 1e-4, 16000).astype(np.float32)
    ev = _run(np.concatenate([noise, _speech(2), noise, _speech(3), noise]))
    final = [e.segment for e in ev if e.kind == "final"]
    assert len(final) == 2
    assert final[0].start == pytest.approx(1.0, abs=0.3) and final[0].end == pytest.approx(3.0, abs=0.3)
    assert final[1].start == pytest.approx(4.0, abs=0.3) and final[1].end == pytest.approx(7.0, abs=0.3)
    assert any(e.kind == "partial" for e in ev)           # có kết quả tạm thời khi đang nói


def test_streaming_bounds_long_speech():
    ev = _run(np.concatenate([np.zeros(16000, np.float32), _speech(40)]))
    final = [e.segment for e in ev if e.kind == "final"]
    assert len(final) >= 3 and all(s.end - s.start <= 15.0 + 1e-6 for s in final)


def test_streaming_silence_yields_nothing():
    assert _run(np.zeros(16000 * 5, np.float32)) == []


def test_streaming_constant_tone_is_background():
    """Ngưỡng VAD thích nghi theo nền: âm đều kéo dài hơn 10 giây được coi là nền ồn."""
    t = np.arange(16000 * 40) / 16000
    assert not [e for e in _run((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)) if e.kind == "final"]
