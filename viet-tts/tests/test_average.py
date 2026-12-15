import tempfile
from pathlib import Path
import pytest
from viettts.average import build_command


def test_average_command(tmp_path):
    cmd=build_command(tmp_path,10000,2)
    text=' '.join(cmd)
    assert 'zipvoice.bin.generate_averaged_model' in text
    assert '--iter 10000' in text
    assert '--avg 2' in text


def test_average_requires_experiment(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_command(tmp_path/'missing',10000,2)
