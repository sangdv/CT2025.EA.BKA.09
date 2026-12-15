from pathlib import Path
import pytest
from viet_speech.config import Config, resolve_tts_files, select_checkpoint


def test_checkpoint_priority(tmp_path):
    for name in ('iter-1000-avg-2.pt', 'iter-2000-avg-2.pt', 'checkpoint-1500.pt'):
        (tmp_path / name).write_bytes(b'test')
    assert select_checkpoint(tmp_path).name == 'iter-2000-avg-2.pt'
    assert select_checkpoint(tmp_path, 'checkpoint-1500.pt').name == 'checkpoint-1500.pt'


def test_model_files(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'tokens.txt').write_text('_\t0')
    (tmp_path / 'model.pt').write_bytes(b'weights')
    a, b, c = resolve_tts_files(tmp_path)
    assert a.name == 'config.json' and b.name == 'tokens.txt' and c.name == 'model.pt'


def test_validate(tmp_path):
    wav = tmp_path / 'prompt.wav'
    wav.write_bytes(b'x')
    Config(mode='tts', prompt_wav=wav, prompt_text='Xin chào').validate()
    with pytest.raises(ValueError):
        Config(mode='tts', prompt_wav=wav).validate()
    with pytest.raises(FileNotFoundError):
        Config(mode='tts', prompt_wav=tmp_path / 'no.wav', prompt_text='Xin chào').validate()


def test_asr_mode_does_not_require_tts_reference():
    Config(mode='asr').validate()
    with pytest.raises(ValueError):
        Config(mode='not-a-mode').validate()
