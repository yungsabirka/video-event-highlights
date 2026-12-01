"""CPU-only failure-path tests for external weight preparation."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_tdeed_reference as prep


class Response(BytesIO):
    def __init__(self, body, content_type="application/octet-stream"):
        super().__init__(body)
        self.headers = {"Content-Type": content_type}


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / ".cache/test-tdeed-preparation"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    def test_confirmation_only_accepts_expected_google_file(self):
        parser = prep.DownloadForm()
        parser.feed('<form id="download-form" action="https://drive.usercontent.google.com/download"><input name="id" value="expected"><input name="confirm" value="a&amp;b"></form>')
        self.assertIn("confirm=a%26b", parser.url("expected"))
        with self.assertRaises(ValueError):
            parser.url("different")
        parser.action = "https://unrelated.example/download"
        with self.assertRaises(ValueError):
            parser.url("expected")

    def test_download_rejects_html_and_wrong_size_without_final_artifact(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "checkpoint.pt"
            for body, content_type in [(b"too long", "application/octet-stream"), (b"<html>quota</html>", "text/html"), (b"x", "application/octet-stream")]:
                with patch.object(prep, "urlopen", return_value=Response(body, content_type)):
                    with self.assertRaises(ValueError):
                        prep.download("https://example.test/a", path, {"bytes": 2})
                self.assertFalse(path.exists())
                self.assertFalse(path.with_suffix(".pt.part").exists())

    def test_same_size_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "source.py"
            with patch.object(prep, "urlopen", return_value=Response(b"bad")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    prep.download("https://example.test/a", path, {"bytes": 3, "sha256": "0" * 64})
            self.assertFalse(path.exists())

    def test_verified_file_is_reused_without_network(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "weights"
            path.write_bytes(b"ok")
            with patch.object(prep, "urlopen", side_effect=AssertionError("network")):
                prep.download("unused", path, {"bytes": 2, "sha256": prep.digest(path)})

    def test_wheel_traversal_and_changed_dependency_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            root = Path(directory)
            wheel = root / "timm.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("timm/../../escape.py", "bad")
            with self.assertRaises(ValueError):
                prep.extract_timm(wheel, root / "deps")
            self.assertFalse((root / "escape.py").exists())
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("timm/__init__.py", "original")
            prep.extract_timm(wheel, root / "deps")
            (root / "deps/timm/__init__.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                prep.extract_timm(wheel, root / "deps")

    def test_state_dict_never_unwraps_or_rewrites_unknown_checkpoint(self):
        class TensorAPI:
            @staticmethod
            def is_tensor(value):
                return isinstance(value, bytes)
        good = {"temp_enc": b"tensor"}
        self.assertIs(prep.checkpoint_state(good, TensorAPI), good)
        for bad in [{}, {"state_dict": good}, {"epoch": 7}]:
            with self.assertRaises(ValueError):
                prep.checkpoint_state(bad, TensorAPI)

    def test_prepare_without_download_does_not_import_model_or_access_network(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            with patch.object(prep, "WORK", Path(directory)), patch.object(prep, "download", side_effect=AssertionError("download")), patch.object(prep, "cpu_check", side_effect=AssertionError("model import")):
                prep.prepare(SimpleNamespace(model="big", download=False, checkpoint=None))
                protocol = json.loads((Path(directory) / "big-preparation.json").read_text())
                self.assertFalse(protocol["gpu_work_authorized_by_this_command"])
                self.assertFalse(protocol["test_used"])
                self.assertFalse(protocol["confirmation_panel_used"])
                prep.prepare(SimpleNamespace(model="big", download=False, checkpoint=None))
                protocol["commit"] = "wrong"
                prep.atomic_json(Path(directory) / "big-preparation.json", protocol)
                with self.assertRaisesRegex(ValueError, "protocol changed"):
                    prep.prepare(SimpleNamespace(model="big", download=False, checkpoint=None))


if __name__ == "__main__":
    unittest.main()
