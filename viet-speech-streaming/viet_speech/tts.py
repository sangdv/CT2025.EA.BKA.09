"""Persistent Vietnamese ZipVoice synthesizer using the upstream inference API."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading

import numpy as np
import soundfile as sf

from .config import Config, resolve_tts_files, source_dir


class ZipVoiceTTS:
    sample_rate = 24000

    def __init__(self, config: Config):
        self.cfg = config
        self.lock = threading.RLock()
        root = source_dir("ZIPVOICE_ROOT", "ZipVoice", "zipvoice/bin/infer_zipvoice.py")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        import torch
        from zipvoice.models.zipvoice import ZipVoice
        from zipvoice.tokenizer.tokenizer import EspeakTokenizer
        from zipvoice.utils.checkpoint import load_checkpoint
        from zipvoice.utils.feature import VocosFbank
        from zipvoice.bin.infer_zipvoice import generate_sentence, get_vocoder

        model_cfg_path, token_path, ckpt_path = resolve_tts_files(config.tts_dir, config.tts_checkpoint)
        info = json.loads(model_cfg_path.read_text(encoding="utf-8"))
        if info["feature"]["type"] != "vocos" or info["feature"]["sampling_rate"] != 24000:
            raise ValueError("ZipVoiceTTS requires a Vocos 24 kHz model")
        self.tokenizer = EspeakTokenizer(token_file=str(token_path), lang="vi")
        self.model = ZipVoice(**info["model"], vocab_size=self.tokenizer.vocab_size,
                              pad_id=self.tokenizer.pad_id)
        if ckpt_path.suffix == ".safetensors":
            from safetensors.torch import load_model
            load_model(self.model, str(ckpt_path), strict=True)
        else:
            load_checkpoint(filename=str(ckpt_path), model=self.model, strict=True)

        self.device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available()
                                   else "cpu" if config.device == "auto" else config.device)
        self.model.to(self.device).eval()
        self.vocoder = get_vocoder().to(self.device).eval()
        self.extractor = VocosFbank()
        self.generate_sentence = generate_sentence
        self.prompt_path = Path(config.prompt_wav).expanduser().resolve()
        self.prompt_text = config.prompt_text
        self.num_step = config.num_step
        self.speed = config.tts_speed

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        text = " ".join(text.strip().split())
        if not text:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        # The upstream generator writes WAV; the model and vocoder remain loaded between calls.
        with self.lock:
            import torch
            with tempfile.TemporaryDirectory(prefix="viettts_") as directory:
                path = Path(directory) / "chunk.wav"
                with torch.inference_mode():
                    self.generate_sentence(
                        save_path=str(path), prompt_text=self.prompt_text,
                        prompt_wav=str(self.prompt_path), text=text,
                        model=self.model, vocoder=self.vocoder,
                        tokenizer=self.tokenizer, feature_extractor=self.extractor,
                        device=self.device, num_step=self.num_step,
                        guidance_scale=1.0, speed=self.speed,
                        sampling_rate=self.sample_rate,
                    )
                wav, sr = sf.read(path, dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                if sr != self.sample_rate:
                    raise RuntimeError(f"Unexpected TTS sample rate: {sr}")
                return np.asarray(wav, dtype=np.float32), sr
