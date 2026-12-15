"""Prepare Lhotse manifests, Vietnamese eSpeak tokens and Vocos features."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .common import DATA_PREFIX, ROOT, read_tsv, run, sha256_file, upstream_env


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--work-dir", type=Path, default=ROOT / "data" / "prepared")
    p.add_argument("--num-jobs", type=int, default=4)
    p.add_argument("--until", choices=["manifests", "tokens", "features"], default="features")
    p.add_argument("--force", action="store_true", help="Xóa output cũ trước khi tái tạo")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.num_jobs < 1:
        p.error("--num-jobs phải >=1")
    raw = args.raw_dir.resolve()
    dest = args.work_dir.resolve()
    for split in ("train", "dev"):
        path = raw / f"{split}.tsv"
        if not path.is_file():
            p.error(f"Thiếu {path}. Tạo TSV với `python prepare_data.py ...` trước.")
        if not next(read_tsv(path), None):
            p.error(f"TSV rỗng: {path}")
    fingerprints = {s: sha256_file(raw / f"{s}.tsv") for s in ("train", "dev")}
    state_path = dest / "manifest_sources.json"
    if state_path.is_file() and json.loads(state_path.read_text(encoding="utf-8")) != fingerprints and not args.force:
        p.error("TSV đã đổi; dùng --force để tái tạo toàn bộ manifest/features tránh dùng cache cũ.")
    env = upstream_env(require_source=not args.dry_run)
    manifest_dir = dest / "manifests"
    fbank_dir = dest / "fbank"
    if args.force and not args.dry_run:
        # Regenerate derived manifests and Fbank features.
        for d in (manifest_dir, fbank_dir):
            if d.is_dir():
                shutil.rmtree(d)
    if not args.dry_run:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        fbank_dir.mkdir(parents=True, exist_ok=True)
        dest.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(fingerprints, indent=2), encoding="utf-8")

    def step(cmd):
        run([sys.executable, "-m", *cmd], env=env, dry_run=args.dry_run)

    for split in ("train", "dev"):
        step(["zipvoice.bin.prepare_dataset", "--tsv-path", str(raw / f"{split}.tsv"),
              "--prefix", f"{DATA_PREFIX}_raw", "--subset", split,
              "--sampling-rate", "24000", "--num-jobs", str(args.num_jobs),
              "--output-dir", str(manifest_dir)])
    if args.until == "manifests":
        return
    for split in ("train", "dev"):
        step(["zipvoice.bin.prepare_tokens", "--input-file", str(manifest_dir / f"{DATA_PREFIX}_raw_cuts_{split}.jsonl.gz"),
              "--output-file", str(manifest_dir / f"{DATA_PREFIX}_cuts_{split}.jsonl.gz"),
              "--tokenizer", "espeak", "--lang", "vi", "--num-jobs", str(args.num_jobs)])
    if args.until == "tokens":
        return
    for split in ("train", "dev"):
        step(["zipvoice.bin.compute_fbank", "--source-dir", str(manifest_dir),
              "--dest-dir", str(fbank_dir), "--dataset", DATA_PREFIX,
              "--subset", split, "--sampling-rate", "24000", "--num-jobs", str(args.num_jobs)])
    if not args.dry_run:
        print("OK: generated", *(str(fbank_dir / f"{DATA_PREFIX}_cuts_{s}.jsonl.gz") for s in ("train", "dev")))


if __name__ == "__main__":
    main()
