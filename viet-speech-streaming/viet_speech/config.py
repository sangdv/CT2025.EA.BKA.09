"""Application configuration and checkpoint discovery."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    mode: str = "both"
    asr_model: str = "vinai/PhoWhisper-small"
    tts_dir: Path = ROOT / "models" / "zipvoice_vi_base"
    tts_checkpoint: str | None = None
    prompt_wav: Path | None = None
    prompt_text: str = ""
    device: str = "auto"
    num_step: int = 16
    min_silence: float = 0.5
    partial_every: float = 0.5
    tts_speed: float = 1.0
    tts_max_chars: int = 160

    def validate(self) -> None:
        if self.mode not in ('asr', 'tts', 'both'):
            raise ValueError('mode must be asr, tts or both')
        if self.mode in ('asr', 'both'):
            if not self.asr_model.strip():
                raise ValueError('ASR model is required')
            if self.min_silence <= 0 or self.partial_every <= 0:
                raise ValueError('ASR stream durations must be positive')
        if self.mode in ('tts', 'both'):
            if not self.prompt_wav or not Path(self.prompt_wav).is_file():
                raise FileNotFoundError('Provide --prompt-wav for ZipVoice')
            if not self.prompt_text.strip():
                raise ValueError('--prompt-text must match reference WAV transcript')
            if self.num_step < 1 or self.tts_speed <= 0:
                raise ValueError('Invalid TTS inference parameters')
            if not 20 <= self.tts_max_chars <= 1000:
                raise ValueError('--tts-max-chars must be between 20 and 1000')


def source_dir(env_name: str, default: str, marker: str) -> Path:
    root = Path(os.getenv(env_name, str(ROOT / "deps" / default))).expanduser().resolve()
    if not (root / marker).is_file():
        raise FileNotFoundError(
            f"Missing {marker} in {root}. Run: bash setup.sh"
        )
    return root


def select_checkpoint(directory: Path, requested: str | None = None) -> Path:
    directory = Path(directory).expanduser().resolve()
    if requested:
        file = Path(requested).expanduser()
        file = file if file.is_absolute() else directory / file
        if not file.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {file}")
        return file.resolve()
    files = list(directory.glob("*.pt")) + list(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .pt or .safetensors checkpoint in {directory}")
    # Prefer VietTTS checkpoint naming, then latest iteration; stable across filesystem order.
    def rank(path: Path):
        m = re.search(r"(?:iter|checkpoint|epoch)-(\d+)", path.name)
        return (int(m.group(1)) if m else -1, "avg" in path.name, path.name)
    return max(files, key=rank)


def resolve_tts_files(directory: Path, checkpoint: str | None = None):
    directory = Path(directory).expanduser().resolve()
    config = directory / "model.json"
    if not config.is_file():
        config = directory / "config.json"
    tokens = directory / "tokens.txt"
    if not config.is_file():
        raise FileNotFoundError(f"Missing model.json or config.json in {directory}")
    if not tokens.is_file():
        raise FileNotFoundError(f"Missing tokens.txt in {directory}")
    return config, tokens, select_checkpoint(directory, checkpoint)
