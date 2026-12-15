import json
import tempfile
import unittest
from pathlib import Path
from viettts.common import resolve_checkpoint


class ModelResolutionTest(unittest.TestCase):
    def test_select_checkpoint_from_many(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "model.json").write_text(json.dumps({"model": {}, "feature": {"sampling_rate": 24000, "type": "vocos"}}))
            (folder / "tokens.txt").write_text("_\t0\n")
            (folder / "a.pt").write_bytes(b"a")
            (folder / "b.pt").write_bytes(b"b")
            with self.assertRaises(ValueError):
                resolve_checkpoint(folder)
            selected = resolve_checkpoint(folder, str(folder / "b.pt"))
            self.assertEqual(selected[2].name, "b.pt")
