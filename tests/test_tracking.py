"""Local MLflow persistence and failure status; no tracking server is required."""

import tempfile
import unittest
from pathlib import Path

from video_event_highlights.training.tracking import LocalRun


class TrackingTests(unittest.TestCase):
    def test_local_artifact_and_failed_run_are_persisted(self):
        parent = Path(__file__).resolve().parents[1] / ".cache/test-tracking"
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temporary.cleanup)
        def dispose_engines():
            from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
            for engine in SqlAlchemyStore._engine_map.values():
                engine.dispose()
        self.addCleanup(dispose_engines)
        # The registered cleanups dispose SQLite before deleting its directory on Windows.
        folder = Path(temporary.name)
        artifact = folder / "input"
        artifact.mkdir()
        (artifact / "value.txt").write_text("local artifact", encoding="utf-8")
        with LocalRun(folder / "store", "test", "success") as run:
            run.param("seed", 42)
            run.metric("diagnostic", 0.5, 3)
            run.artifacts(artifact)
        self.assertEqual(run.client.get_run(run.run_id).info.status, "FINISHED")
        self.assertEqual(run.client.get_metric_history(run.run_id, "diagnostic")[0].step, 3)
        self.assertIn("value.txt", {v.path for v in run.client.list_artifacts(run.run_id)})
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with LocalRun(folder / "store", "test", "failure") as failed:
                raise RuntimeError("intentional")
        self.assertEqual(failed.client.get_run(failed.run_id).info.status, "FAILED")


if __name__ == "__main__":
    unittest.main()
