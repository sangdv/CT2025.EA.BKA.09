import os
from pathlib import Path
import subprocess
import sys


def test_commands_show_help():
    root = Path(__file__).resolve().parents[1]
    for script in ('run_demo.py', 'run_asr.py', 'run_tts.py', 'download_tts.py', 'check_setup.py'):
        result = subprocess.run([sys.executable, str(root / script), '--help'],
                                cwd=root, text=True, capture_output=True)
        assert result.returncode == 0, (script, result.stderr)
