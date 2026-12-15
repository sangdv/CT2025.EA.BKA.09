"""Check config, eSpeak Vietnamese token coverage and strict checkpoint load."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import ROOT, resolve_checkpoint, model_paths, upstream_env, UPSTREAM_DIR


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "zipvoice_vi_base")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--text", default="Xin chào, đây là bản kiểm tra tổng hợp giọng nói tiếng Việt.")
    p.add_argument("--skip-weights", action="store_true", help="Chỉ kiểm tra tokenizer/config, không load 500MB checkpoint")
    args = p.parse_args(argv)
    if args.skip_weights:
        model_dir = args.model_dir.expanduser().resolve()
        cfg = model_dir / "model.json"
        if not cfg.exists():
            cfg = model_dir / "config.json"
        tokens = model_dir / "tokens.txt"
        for path in (cfg, tokens):
            if not path.is_file():
                raise FileNotFoundError(path)
        checkpoint = "(skipped)"
    else:
        cfg, tokens, checkpoint = resolve_checkpoint(args.model_dir, args.checkpoint)
    meta = json.loads(cfg.read_text(encoding="utf-8"))
    print(f"config: {cfg}\ntokens: {tokens}\ncheckpoint: {checkpoint}")
    upstream_env()
    # Load the model definition from the pinned ZipVoice source.
    sys.path.insert(0, str(UPSTREAM_DIR))
    from zipvoice.tokenizer.tokenizer import EspeakTokenizer
    tokenizer = EspeakTokenizer(str(tokens), lang="vi")
    raw = tokenizer.texts_to_tokens([args.text])[0]
    matched = [x for x in raw if x in tokenizer.token2id]
    if not raw:
        raise RuntimeError("eSpeak returned zero tokens for Vietnamese test text")
    ratio = len(matched) / len(raw)
    print(f"Tokenizer espeak/vi: {len(matched)}/{len(raw)} tokens mapped ({ratio:.1%})")
    if ratio < 0.99:
        raise RuntimeError("Tỷ lệ OOV cao. Sai tokenizer hoặc checkpoint không tương thích.")
    if args.skip_weights:
        print("PASS: configuration and tokenizer (checkpoint weights not tested)")
        return
    import torch
    from zipvoice.models.zipvoice import ZipVoice
    from zipvoice.utils.checkpoint import load_checkpoint
    model = ZipVoice(**meta["model"], vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    load_checkpoint(checkpoint, model=model, strict=True)
    print(f"PASS: strict checkpoint load; parameters={sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
