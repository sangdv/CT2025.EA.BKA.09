import argparse
import json
import tempfile
import unittest
from pathlib import Path

from viettts.train import build_command


class TrainLauncherTest(unittest.TestCase):
    def test_cli_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "models"
            model.mkdir()
            (model / "model.json").write_text(json.dumps({"model": {}, "feature": {"sampling_rate": 24000, "type": "vocos"}}))
            (model / "tokens.txt").write_text("_\t0\n")
            (model / "iter-525000-avg-2.pt").write_bytes(b"fake for CLI-only test")
            work = root / "prepared" / "fbank"
            work.mkdir(parents=True)
            for split in ("train", "dev"):
                (work / f"viettts_cuts_{split}.jsonl.gz").write_bytes(b"placeholder for CLI-only test")
            args = argparse.Namespace(model_dir=model, checkpoint=None, work_dir=root / "prepared",
                exp_dir=root / "runs", num_iters=3, batch_duration=30.0, learning_rate=1e-4,
                save_every=1, average_period=1, num_workers=0, num_buckets=2, world_size=1,
                seed=42, start_epoch=1, fp16=True, tensorboard=False, on_the_fly_feats=False)
            cmd = build_command(args)
            joined = " ".join(cmd)
            self.assertIn("zipvoice.bin.train_zipvoice", joined)
            self.assertIn("--tokenizer espeak --lang vi", joined)
            self.assertIn("--finetune true", joined)
            self.assertIn("--dataset custom", joined)
            self.assertIn("--checkpoint", joined)
