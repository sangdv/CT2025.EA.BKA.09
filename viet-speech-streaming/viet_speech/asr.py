"""Adapter to the VietASR inference module and streaming recognizer."""
from __future__ import annotations

from pathlib import Path
import os
import sys

from .config import ROOT, source_dir


def _nam_inference():
    root = source_dir("VIETASR_ROOT", "VietASR", "infer/inference.py")
    import importlib.util
    module_name = "_vietspeech_vietasr_inference"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = root / "infer" / "inference.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load VietASR inference module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def make_asr(spec: str, device: str = "auto"):
    mod = _nam_inference()
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if (Path(spec) / "model.pt").is_file():
        # VietASR's Zipformer loader locates its icefall source via ICEFALL_DIR.
        if not os.getenv("ICEFALL_DIR"):
            path = ROOT / "deps" / "icefall"
            if path.is_dir():
                os.environ["ICEFALL_DIR"] = str(path)
        return mod.ZipformerASR(spec, device=device)
    return mod.WhisperASR(spec, device=device)


def make_stream(asr, min_silence: float = 0.5, partial_every: float = 0.5):
    mod = _nam_inference()
    cfg = mod.StreamConfig(min_silence=min_silence, partial_every=partial_every)
    return mod.StreamingRecognizer(asr, cfg)


def load_audio(path):
    return _nam_inference().load_audio(path)
