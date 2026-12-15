"""Inspect model files and source dependencies without initializing the models."""
from pathlib import Path
import argparse
import importlib.util
import os

from viet_speech.config import ROOT, resolve_tts_files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['asr', 'tts', 'both'], default='both')
    p.add_argument('--asr-model', default='vinai/PhoWhisper-small')
    p.add_argument('--tts-dir', type=Path, default=ROOT / 'models' / 'zipvoice_vi_base')
    args = p.parse_args()
    print('Project:', ROOT)
    sources = []
    if args.mode in ('asr', 'both'):
        sources.append(('VietASR', 'VIETASR_ROOT', 'infer/inference.py'))
    if args.mode in ('tts', 'both'):
        sources.append(('ZipVoice', 'ZIPVOICE_ROOT', 'zipvoice/bin/infer_zipvoice.py'))
    for name, env, marker in sources:
        location = Path(os.environ.get(env, ROOT / 'deps' / name))
        print(name + ':', 'READY' if (location / marker).is_file() else 'MISSING (bash setup.sh)')
    if args.mode in ('asr', 'both'):
        if Path(args.asr_model, 'model.pt').is_file():
            print('ASR: local Zipformer', args.asr_model)
            if not (ROOT / 'deps' / 'icefall').is_dir() and not os.getenv('ICEFALL_DIR'):
                print('icefall: run bash setup.sh --with-icefall')
        else:
            print('ASR: PhoWhisper', args.asr_model)
    if args.mode in ('tts', 'both'):
        try:
            print('TTS model:', *(str(file) for file in resolve_tts_files(args.tts_dir)), sep='\n  ')
        except (FileNotFoundError, ValueError) as exc:
            print('TTS model MISSING:', exc)
    for name in ['torch', 'fastapi']:
        print(name + ':', 'READY' if importlib.util.find_spec(name) else 'MISSING')


if __name__ == '__main__':
    main()
