import tempfile
import unittest
from pathlib import Path

from viettts.common import normalized_text, partition, read_tsv, write_tsv


class CommonTest(unittest.TestCase):
    def test_unicode_and_whitespace(self):
        self.assertEqual(normalized_text("  Tiê\u0301ng   Viê\u0323t\n"), "Tiếng Việt")

    def test_text_grouped_split(self):
        self.assertEqual(partition("Xin chào"), partition("Xin   chào"))
        parts = {partition(f"Số mẫu thứ {i}") for i in range(500)}
        self.assertEqual(parts, {"train", "dev"})

    def test_tsv_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "test.tsv"
            write_tsv(f, [["id-1", "Xin chào", "/tmp/a.wav"], ["id-2", "Hà Nội", "/tmp/b.wav", "0", "1.5"]])
            rows = list(read_tsv(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][-1], ["0", "1.5"])

    def test_tsv_bad_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "bad.tsv"
            f.write_text("bad\tbroken\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_tsv(f))
