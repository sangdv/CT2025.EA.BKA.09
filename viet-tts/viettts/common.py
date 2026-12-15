"""Small dependency-light helpers shared by all commands."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_REF = "2f7326fbfe999a3ad179e3f1af82a424d4a62819"
UPSTREAM_DIR = ROOT / "zipvoice_upstream"
DATA_PREFIX = "viettts"


def normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def valid_text(text: str) -> bool:
    return bool(text and len(text) >= 3 and "<unk>" not in text.lower() and "\x00" not in text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def partition(text: str, seed: int = 42, dev_ratio: float = 0.10) -> str:
    """Stable text-grouped split: exact duplicate transcripts map to the same subset."""
    if not (0 < dev_ratio < 0.5):
        raise ValueError("dev_ratio phải nằm trong khoảng (0, 0.5)")
    key = f"{seed}|{normalized_text(text).casefold()}".encode("utf-8")
    n = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return "dev" if n / 2**64 < dev_ratio else "train"


def read_tsv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for lineno, fields in enumerate(csv.reader(f, delimiter="\t"), 1):
            if not fields or all(not value.strip() for value in fields):
                continue
            if len(fields) not in (3, 5):
                raise ValueError(f"{path}:{lineno}: yêu cầu 3 hoặc 5 cột TSV, có {len(fields)}")
            sample_id, text, wav_path = fields[:3]
            yield lineno, sample_id.strip(), normalized_text(text), wav_path.strip(), fields[3:]


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerows(rows)


def run(cmd: list[str], *, env: dict | None = None, dry_run: bool = False) -> None:
    printable = " ".join(__import__("shlex").quote(x) for x in cmd)
    print("$", printable, flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def upstream_env(*, require_source: bool = True) -> dict:
    """Use the pinned ZipVoice source prepared by the one-time setup.sh command."""
    trainer = UPSTREAM_DIR / "zipvoice" / "bin" / "train_zipvoice.py"
    if require_source and not trainer.is_file():
        raise FileNotFoundError(
            "Chua thiet lap ZipVoice. Chay `bash setup.sh` mot lan "
            "de cai framework nen vao ./zipvoice_upstream."
        )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(UPSTREAM_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def model_paths(model_dir: Path, *, require_unambiguous_checkpoint: bool = True):
    model_dir = model_dir.expanduser().resolve()
    config = model_dir / "model.json"
    if not config.exists() and (model_dir / "config.json").exists():
        config = model_dir / "config.json"
    tokens = model_dir / "tokens.txt"
    candidates = sorted(model_dir.glob("*.pt"))
    for path in (config, tokens):
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path}")
    if not candidates:
        raise FileNotFoundError(f"Thiếu checkpoint .pt trong {model_dir}")
    meta = json.loads(config.read_text(encoding="utf-8"))
    assert "model" in meta and "feature" in meta, "model.json thiếu model hoặc feature"
    if meta["feature"].get("sampling_rate") != 24000 or meta["feature"].get("type") != "vocos":
        raise ValueError("Package yêu cầu checkpoint ZipVoice Vocos 24 kHz.")
    expected = model_dir / "iter-525000-avg-2.pt"
    checkpoint = expected if expected.is_file() else (candidates[0] if len(candidates) == 1 else None)
    if checkpoint is None and require_unambiguous_checkpoint:
        raise ValueError("Có nhiều file .pt; hãy chọn checkpoint bằng --checkpoint")
    return config, tokens, checkpoint


def resolve_checkpoint(model_dir: Path, name: str | None = None):
    cfg, tok, inferred = model_paths(model_dir, require_unambiguous_checkpoint=(name is None))
    chk = (Path(name).expanduser().resolve() if name else inferred)
    if not chk.is_file():
        raise FileNotFoundError(chk)
    return cfg, tok, chk


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise __import__("argparse").ArgumentTypeError("Phải >= 1")
    return n
