import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from video_event_highlights.common.budget import LEDGER_FILE, PAUSE_FILE, RunBudget, StopRun
from video_event_highlights.common.io import atomic_write_bytes, atomic_write_json, read_json, sha256_file


class IoTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_atomic_json_round_trip_and_hash(self):
        path = self.root / "nested/record.json"
        digest = atomic_write_json(path, {"b": 1, "a": "ґ"})
        self.assertEqual(read_json(path), {"a": "ґ", "b": 1})
        self.assertEqual(digest, sha256_file(path))
        self.assertTrue(path.read_text(encoding="utf-8").startswith('{\n  "a"'))
        self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_overwrite_and_large_file_hash(self):
        path = self.root / "blob.bin"
        atomic_write_bytes(path, b"old")
        content = bytes(range(256)) * 9000  # larger than one read chunk
        atomic_write_bytes(path, content)
        self.assertEqual(sha256_file(path), hashlib.sha256(content).hexdigest())


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.work = Path(self.folder.name)
        self.config = self.work / "budget.json"
        self.config.write_text(json.dumps({"cap": 1}), encoding="utf-8")

    def tearDown(self):
        self.folder.cleanup()

    def make(self, **overrides):
        options = dict(runtime_cap_seconds=3600, cache_cap_bytes=1000)
        options.update(overrides)
        return RunBudget(self.work, self.config, **options)

    def test_reservation_is_charged_and_resumed(self):
        budget = self.make()
        budget.check()
        self.assertEqual(read_json(self.work / LEDGER_FILE)["charged_seconds"], 60)
        budget.close()
        spent = read_json(self.work / LEDGER_FILE)["charged_seconds"]
        self.assertLess(spent, 60)
        self.assertEqual(self.make().prior, spent)

    def test_cap_and_pause(self):
        with self.assertRaisesRegex(StopRun, "budget reached"):
            self.make(runtime_cap_seconds=0).check()
        (self.work / PAUSE_FILE).touch()
        budget = self.make()
        budget.check()  # pause applies only at saved boundaries
        with self.assertRaisesRegex(StopRun, "Paused"):
            budget.check(boundary=True)

    def test_session_limit(self):
        budget = self.make(session_minutes=1 / 60)
        budget.check(boundary=True)
        budget.started -= 1.5  # Windows monotonic clock ticks every ~16 ms, so do not sleep
        with self.assertRaisesRegex(StopRun, "Paused"):
            budget.check(boundary=True)

    def test_changed_budget_is_refused(self):
        self.make().check()
        self.config.write_text(json.dumps({"cap": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "budget changed"):
            self.make()

    def test_cache_cap(self):
        budget = self.make(cache_cap_bytes=10)
        budget.cache_write(self.work / "cache/a.bin", b"12345")
        self.assertEqual(budget.cache_used, 5)
        with self.assertRaisesRegex(StopRun, "cache budget"):
            budget.cache_write(self.work / "cache/b.bin", b"123456")
        self.assertEqual(self.make().cache_used, 5)


if __name__ == "__main__":
    unittest.main()
