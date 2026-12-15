"""Start the independent streaming ASR and TTS browser demonstration."""
from __future__ import annotations

import argparse
from pathlib import Path

from viet_speech.config import Config, ROOT, resolve_tts_files
from viet_speech.server import create_app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['asr', 'tts', 'both'], default='both',
                   help='Load ASR, TTS or both independent services')
    p.add_argument('--asr-model', default='vinai/PhoWhisper-small')
    p.add_argument('--tts-dir', type=Path, default=ROOT / 'models' / 'zipvoice_vi_base')
    p.add_argument('--tts-checkpoint', default=None)
    p.add_argument('--prompt-wav', type=Path, default=None)
    p.add_argument('--prompt-text', default='')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--num-step', type=int, default=16)
    p.add_argument('--tts-speed', type=float, default=1.0)
    p.add_argument('--tts-max-chars', type=int, default=160)
    p.add_argument('--min-silence', type=float, default=0.5)
    p.add_argument('--partial-every', type=float, default=0.5)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=7860)
    args = p.parse_args(argv)
    cfg = Config(asr_model=args.asr_model, tts_dir=args.tts_dir,
                 tts_checkpoint=args.tts_checkpoint, prompt_wav=args.prompt_wav,
                 prompt_text=args.prompt_text, mode=args.mode, device=args.device,
                 num_step=args.num_step, tts_speed=args.tts_speed,
                 tts_max_chars=args.tts_max_chars,
                 min_silence=args.min_silence, partial_every=args.partial_every)
    cfg.validate()
    if cfg.mode in ('tts', 'both'):
        resolve_tts_files(cfg.tts_dir, cfg.tts_checkpoint)
    import uvicorn
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
