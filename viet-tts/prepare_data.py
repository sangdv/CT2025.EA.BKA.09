#!/usr/bin/env python3
"""Step 1: create UTF-8 Vietnamese train/dev TSV and audio from local/HF sources.

Examples:
  python prepare_data.py from-disk --limit 400
  python prepare_data.py from-hf --limit 400
  python prepare_data.py from-tsv --input-tsv /data/manifest.tsv
"""
import os
import sys

from viettts.data import main


if __name__ == '__main__':
    main()
    if len(sys.argv) > 1 and sys.argv[1] == 'from-hf':
        # HF streaming + Arrow can leave a partially consumed C++ iterator
        # for Python's shutdown finalizers. All output files are closed by
        # main(); flush logs and exit the one-shot CLI without those finalizers.
        sys.stdout.flush()
        sys.stderr.flush()
        print('from-hf complete; exiting.', flush=True)
        os._exit(0)
