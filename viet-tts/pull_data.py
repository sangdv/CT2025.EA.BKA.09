#!/usr/bin/env python3
"""Download and cache the OpenViSpeech dataset in Hugging Face Arrow format.

The cached dataset can be loaded by prepare_data.py using from-disk.
"""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='NamCyan/OpenViSpeech')
    p.add_argument('--output', type=Path, default=Path('data/OpenViSpeech'))
    args = p.parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f'{output} already exists; reusing cached data (no download).')
        return
    from datasets import load_dataset
    dataset = load_dataset(args.dataset)
    print(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output))
    print(f'OpenViSpeech saved at {output}')


if __name__ == '__main__':
    main()
