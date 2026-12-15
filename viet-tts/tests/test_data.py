import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path

from viettts.data import decode_hf_audio, from_tsv, inspect_tsv, resample_to_24k

try:
    import numpy as np
    import soundfile as sf
    HAVE_AUDIO = True
except ImportError:
    HAVE_AUDIO = False


@unittest.skipUnless(HAVE_AUDIO, "install soundfile+numpy")
class DataTest(unittest.TestCase):
    def test_decode_audio_array(self):
        x = np.zeros((2, 22050), np.float32)
        y, sr = decode_hf_audio({"array": x, "sampling_rate": 22050})
        self.assertEqual(y.ndim, 1)
        self.assertEqual(sr, 22050)
        self.assertEqual(len(resample_to_24k(y, sr)), 24000)

    def test_decode_audio_bytes(self):
        b = io.BytesIO()
        sf.write(b, np.zeros(16000, dtype="float32"), 16000, format="WAV")
        out, sr = decode_hf_audio({"bytes": b.getvalue()})
        self.assertEqual(sr, 16000)
        self.assertEqual(len(out), 16000)

    def test_local_tsv_validation_and_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # 2 seconds, real WAV format for manifest checking; not actual speech.
            wav = root / "a.wav"
            sf.write(wav, np.zeros(32000, np.float32), 16000)
            tsv = root / "input.tsv"
            with tsv.open("w", encoding="utf-8") as f:
                for n in range(100):
                    f.write(f"{n}\tCâu tiếng Việt có số thứ tự {n}\t{wav}\n")
                f.write(f"bad\t<unk> lỗi này\t{wav}\n")
            good, rejected = inspect_tsv(tsv, 1, 20)
            self.assertEqual(len(good), 100)
            self.assertEqual(rejected["invalid_text"], 1)
            args = argparse.Namespace(input_tsv=tsv, min_sec=1, max_sec=20, skip_audio_check=False,
                                      limit=0, dedup_text=True, seed=42, dev_ratio=0.1, output_dir=root / "raw")
            from_tsv(args)
            self.assertTrue((root / "raw" / "train.tsv").is_file())
            self.assertTrue((root / "raw" / "dev.tsv").is_file())
            meta = json.loads((root / "raw" / "summary.json").read_text())
            self.assertEqual(sum(meta["counts"].values()), 100)
