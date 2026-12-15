import struct
import numpy as np
import soundfile as sf
from viet_speech.audio import decode_pcm16, pcm16_bytes, tts_packet, wav_bytes, join_audio


def test_pcm16_roundtrip():
    original = np.array([-1, -0.1, 0, 0.1, 1], dtype=np.float32)
    recovered = decode_pcm16(pcm16_bytes(original))
    assert np.max(np.abs(original - recovered)) < 0.0001


def test_invalid_pcm():
    import pytest
    with pytest.raises(ValueError):
        decode_pcm16(b'\x01')
    with pytest.raises(ValueError):
        decode_pcm16(b'\0' * (128 * 1024 + 2))


def test_tts_header():
    x = tts_packet(6, np.array([0.5, -0.5], np.float32))
    assert struct.unpack('<4sIII', x[:16]) == (b'TTS1', 6, 24000, 2)
    assert len(x) == 20


def test_wav_bytes():
    from io import BytesIO
    buf = BytesIO(wav_bytes(np.zeros(320, dtype=np.float32)))
    data, sample_rate = sf.read(buf)
    assert sample_rate == 24000
    assert len(data) == 320


def test_join_audio():
    wav = join_audio([np.ones(10), np.zeros(10)], 100, gap_s=.1)
    assert len(wav) == 30
    assert np.allclose(wav[10:20], 0)
