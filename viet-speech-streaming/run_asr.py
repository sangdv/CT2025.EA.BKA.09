"""Recognize an audio file via VietASR's independent streaming recognizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from viet_speech.config import Config, ROOT


def run(input_audio: Path, output: Path, asr_model: str, device: str,
        chunk_seconds: float, min_silence: float, partial_every: float):
    import numpy as np
    from viet_speech.asr import load_audio, make_asr, make_stream

    model = make_asr(asr_model, device)
    stream = make_stream(model, min_silence=min_silence, partial_every=partial_every)
    samples = load_audio(input_audio)
    step = max(1, int(16000 * chunk_seconds))
    segments = []

    def accept(events):
        for event in events:
            if event.kind != 'final' or not event.segment.text.strip():
                continue
            segment = {'start': round(event.segment.start, 3),
                       'end': round(event.segment.end, 3),
                       'text': event.segment.text.strip()}
            segments.append(segment)
            print(f'[{segment["start"]:.2f}-{segment["end"]:.2f}] {segment["text"]}', flush=True)

    for i in range(0, len(samples), step):
        accept(stream.accept(np.asarray(samples[i:i + step], dtype=np.float32)))
    accept(stream.flush())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'input': str(input_audio), 'segments': segments},
                                 ensure_ascii=False, indent=2), encoding='utf-8')
    output.with_suffix('.txt').write_text(' '.join(s['text'] for s in segments), encoding='utf-8')
    print('Saved:', output, 'and', output.with_suffix('.txt'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'asr.json')
    p.add_argument('--asr-model', default='vinai/PhoWhisper-small')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--chunk', type=float, default=0.32)
    p.add_argument('--min-silence', type=float, default=0.5)
    p.add_argument('--partial-every', type=float, default=0.5)
    args = p.parse_args(argv)
    if args.chunk <= 0:
        p.error('--chunk must be positive')
    Config(mode='asr', asr_model=args.asr_model, min_silence=args.min_silence,
           partial_every=args.partial_every).validate()
    run(args.input, args.output, args.asr_model, args.device,
        args.chunk, args.min_silence, args.partial_every)


if __name__ == '__main__':
    main()
