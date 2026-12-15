"""Download Vietnamese model configuration, tokens and initialization checkpoint."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .common import ROOT

DEFAULT_REPO = "hynt/ZipVoice-Vietnamese-2500h"
DEFAULT_CKPT = "iter-525000-avg-2.pt"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    p.add_argument("--revision", default="main", help="Hugging Face model revision (branch, tag or commit)")
    p.add_argument("--checkpoint-name", default=DEFAULT_CKPT)
    p.add_argument("--output-dir", type=Path, default=ROOT / "models" / "zipvoice_vi_base")
    args = p.parse_args(argv)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Cài đặt: pip install -r requirements.txt") from exc

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "tokens.txt", args.checkpoint_name):
        print(f"Downloading {args.repo_id}/{filename} ...", flush=True)
        src = Path(hf_hub_download(repo_id=args.repo_id, filename=filename, revision=args.revision))
        shutil.copy2(src, out / filename)
    shutil.copy2(out / "config.json", out / "model.json")
    meta = {
        "repo_id": args.repo_id, "revision": args.revision,
        "checkpoint_name": args.checkpoint_name,
        "model_license": "CC-BY-NC-SA-4.0",
        "upstream": "https://github.com/k2-fsa/ZipVoice",
    }
    (out / "model_source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Downloaded model to {out}")


if __name__ == "__main__":
    main()
