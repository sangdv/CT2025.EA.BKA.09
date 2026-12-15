"""Average model checkpoints using the ZipVoice checkpoint utility."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from .common import ROOT, run, upstream_env


def build_command(exp_dir: Path, iteration: int, avg: int):
    if iteration < 1 or avg < 2:
        raise ValueError('--iter >=1 and --avg >=2 are required')
    if not exp_dir.is_dir():
        raise FileNotFoundError(exp_dir)
    # Checkpoint selection and averaging are handled by ZipVoice.
    return [sys.executable, '-m', 'zipvoice.bin.generate_averaged_model',
            '--iter', str(iteration), '--avg', str(avg),
            '--model-name', 'zipvoice', '--exp-dir', str(exp_dir)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp-dir',type=Path,default=ROOT/'runs'/'viettts_finetune')
    p.add_argument('--iter',type=int,required=True,help='Last checkpoint iteration, e.g. 10000')
    p.add_argument('--avg',type=int,default=2)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(argv)
    cmd=build_command(a.exp_dir.resolve(),a.iter,a.avg)
    env=upstream_env(require_source=not a.dry_run)
    run(cmd,env=env,dry_run=a.dry_run)

if __name__=='__main__':
    main()
