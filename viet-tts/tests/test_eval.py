import tempfile
from pathlib import Path
import pytest
from viettts.eval import choose_checkpoint, build_command


def test_pick_newest_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for name in ('checkpoint-20.pt', 'checkpoint-100.pt', 'checkpoint-9.pt'):
            (p/name).write_bytes(b'fake')
        assert choose_checkpoint(p, None).name=='checkpoint-100.pt'


def test_eval_command_uses_vietnamese_phonemes():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for name in ('model.json','tokens.txt','checkpoint-3.pt','prompt.wav'):
            (p/name).write_bytes(b'fake')
        cmd=build_command(p,p/'checkpoint-3.pt',p/'prompt.wav','Xin chào','Xin chào Việt Nam',p/'out.wav',16)
        assert cmd[cmd.index('--tokenizer')+1]=='espeak'
        assert cmd[cmd.index('--lang')+1]=='vi'


def test_eval_missing_file_fails():
    with pytest.raises(FileNotFoundError):
        build_command(Path('/tmp/missing_model'),Path('/tmp/missing.pt'),Path('/tmp/missing.wav'),'Xin','Chào',Path('/tmp/o.wav'),16)
