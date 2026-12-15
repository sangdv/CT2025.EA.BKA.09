"""Synthesize Vietnamese text by successive ZipVoice segments into one WAV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from viet_speech.audio import join_audio
from viet_speech.config import Config, ROOT, resolve_tts_files
from viet_speech.text_stream import segment_text


def run(cfg: Config, text: str, output: Path):
    import soundfile as sf
    from viet_speech.tts import ZipVoiceTTS

    model = ZipVoiceTTS(cfg)
    segments = segment_text(text, cfg.tts_max_chars)
    if not segments:
        raise ValueError('Input text is empty')
    results = []
    chunks = []
    for index, sentence in enumerate(segments, start=1):
        samples, sr = model.synthesize(sentence)
        chunks.append(samples)
        results.append({'seq': index, 'text': sentence, 'audio_seconds': len(samples) / sr})
        print(f'[{index}/{len(segments)}] {sentence}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, join_audio(chunks, model.sample_rate), model.sample_rate)
    report = output.with_suffix('.json')
    report.write_text(json.dumps({'output': str(output), 'segments': results},
                                 ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved:', output, 'and', report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    text_group = p.add_mutually_exclusive_group(required=True)
    text_group.add_argument('--text')
    text_group.add_argument('--text-file', type=Path)
    p.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'tts.wav')
    p.add_argument('--tts-dir', type=Path, default=ROOT / 'models' / 'zipvoice_vi_base')
    p.add_argument('--tts-checkpoint', default=None)
    p.add_argument('--prompt-wav', type=Path, required=True)
    p.add_argument('--prompt-text', required=True)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--num-step', type=int, default=16)
    p.add_argument('--tts-speed', type=float, default=1.0)
    p.add_argument('--tts-max-chars', type=int, default=160)
    args = p.parse_args(argv)
    text = args.text if args.text is not None else args.text_file.read_text(encoding='utf-8')
    cfg = Config(mode='tts', tts_dir=args.tts_dir,
                 tts_checkpoint=args.tts_checkpoint, prompt_wav=args.prompt_wav,
                 prompt_text=args.prompt_text, device=args.device,
                 num_step=args.num_step, tts_speed=args.tts_speed,
                 tts_max_chars=args.tts_max_chars)
    cfg.validate()
    resolve_tts_files(cfg.tts_dir, cfg.tts_checkpoint)
    run(cfg, text, args.output)


if __name__ == '__main__':
    main()
