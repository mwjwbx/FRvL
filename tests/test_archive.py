import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from frvl.archive import INDEX, fetch


class DownloadTest(TestCase):
    def test_index(self):
        for name, entry in INDEX.items():
            self.assertEqual(entry["size"], sum(s["size"] for s in entry["parts"]))
            self.assertEqual(Path(entry["filename"]).stem, name)
            for i, part in enumerate(entry["parts"], 1):
                suffix = f".part{i:03d}" if len(entry["parts"]) > 1 else ""
                self.assertEqual(part["name"], entry["filename"] + suffix)
                self.assertRegex(part["sha256"], r"^[0-9a-f]{64}$")
            for link in ("autoencoder", "prior"):
                if link in entry.get("config", {}):
                    self.assertIn(entry["config"][link], INDEX)

    def test_resume_and_verify(self):
        def metadata(name, x):
            return dict(name=name, size=len(x), sha256=hashlib.sha256(x).hexdigest())

        row = dict(
            metadata("x", b"one-two"),
            tag="test",
            filename="x.pt",
            parts=[metadata("a", b"one"), metadata("b", b"-two")],
        )
        with TemporaryDirectory() as d:
            folder = Path(d)
            with patch(
                "frvl.archive.urlopen", side_effect=[io.BytesIO(b"one"), OSError("break")]
            ), patch("frvl.archive.time.sleep", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    fetch(row, folder)
            self.assertFalse((folder / "x.pt").exists())
            with patch("frvl.archive.urlopen", return_value=io.BytesIO(b"-two")) as get:
                out = fetch(row, folder)
                self.assertEqual(get.call_count, 1)
            self.assertEqual(fetch(row, folder, True).read_bytes(), b"one-two")
            out.write_bytes(b"one-bad")
            with self.assertRaises(ValueError):
                fetch(row, folder)
            self.assertEqual(out.read_bytes(), b"one-bad")
