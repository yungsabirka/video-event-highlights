"""Distant timestamps, read-only source caches and warm-checkpoint selection."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_context32 as context32


class Guard:
    def check(self, **kwargs):
        pass


class ToyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.output = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.fill_(-4)

    def forward(self, features, mask):
        return self.output(features[:, 0])


class Context32Tests(unittest.TestCase):
    def test_main_enters_and_releases_all_session_locks(self):
        class StopAtBoundary:
            closed = False

            def check(self, **kwargs):
                raise context32.runner.StopRun("Entry check finished")

            def close(self):
                self.closed = True

        guard = StopAtBoundary()
        plan = {"environment": {"gpu": "fixture", "torch": str(torch.__version__), "packages": {}},
                "budget": {}}
        scratch = ROOT / ".cache/test-context32"
        scratch.mkdir(parents=True, exist_ok=True)
        previous_threads = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as temporary:
                root = Path(temporary)
                work = root / "h01"
                matched_work = root / "matched"
                test_work = root / "runs/sai-goal-test"
                matched_work.mkdir()
                test_work.mkdir(parents=True)
                with (
                    patch.object(context32, "ROOT", root),
                    patch.object(context32, "WORK", work),
                    patch.object(context32.matched, "WORK", matched_work),
                    patch.object(context32, "prepare", return_value=(None, None, plan)),
                    patch.object(context32.runner, "Budget", return_value=guard),
                    patch.object(context32, "stage", side_effect=AssertionError("Training must not run")),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                    patch.object(sys, "argv", ["run_sai_goal_context32.py", "--session-minutes", "30"]),
                ):
                    context32.main()
                self.assertTrue(guard.closed)
                self.assertTrue((work / "plan.json").is_file())
                for folder in (test_work, matched_work, work):
                    self.assertTrue((folder / "session.lock").is_file())
                    with context32.runner.locked_session(folder, False):
                        pass
        finally:
            torch.set_num_threads(previous_threads)

    def test_source_cache_writes_are_rejected(self):
        guard = context32.ReadOnlyCache(Guard())
        guard.check(boundary=True)
        with self.assertRaisesRegex(FileNotFoundError, "Restore"):
            guard.cache_write(Path("source.pt"), {})

    def test_far_features_follow_video_time_and_preserve_central_features(self):
        rows = [{"video_path": "synthetic", "start_ms": i * 1000, "end_ms": i * 1000 + 8000,
                 "duration_ms": 40000} for i in range(33)]
        for family in ("resnet18", "x3d_s", "slowfast_r50"):
            with self.subTest(family=family):
                if family == "resnet18":
                    coordinates = [context32.frame_centres(r["start_ms"], r["end_ms"], 16) for r in rows]
                    flank = 8
                else:
                    recipe = context32.matched.toml("video-extractors.toml")[family]
                    coordinates = [[a for a, _ in context32.audio.video_control.subclip_bounds(
                        r["start_ms"], r["end_ms"], recipe)] for r in rows]
                    flank = 1
                central = torch.tensor(coordinates).unsqueeze(-1).float()
                local = torch.full((len(rows), central.shape[1] + 2 * flank, 1), -1.)
                local[:, flank:-flank] = central
                mask = torch.zeros(local.shape[:2], dtype=torch.bool)
                labels = torch.zeros(len(rows), 1)
                part = (Path("unused"), "assessment", [rows], "fixture")
                with patch.object(context32, "local_data", return_value=(local.clone(), mask, labels)):
                    x, padded, target = context32.read_data(
                        ({},), part, labels, family, "assessment", 32, Guard(), "fixture", "parent")
                torch.testing.assert_close(x[:, flank:-flank], central)
                self.assertIs(target, labels)
                _, jobs = context32.far_plan([rows], family)
                for i, sides in enumerate(jobs):
                    for destination, job in zip((0, x.shape[1] - flank), sides):
                        if job is None:
                            self.assertTrue(padded[i, destination:destination + flank].all())
                        elif family == "resnet18":
                            expected = torch.tensor(context32.frame_centres(job[0], job[1], 8))
                            torch.testing.assert_close(x[i, destination:destination + flank, 0], expected)
                        else:
                            self.assertEqual(float(x[i, destination, 0]), job[0])

    def test_initial_checkpoint_survives_worsening_training_and_resume(self):
        context32.runner.torch = torch
        scratch = ROOT / ".cache/test-context32"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            folder = Path(temporary)
            model = ToyHead()
            optimizer = torch.optim.Adam(model.parameters(), lr=1.)
            features = torch.zeros(4, 1, 1)
            mask = torch.zeros(4, 1, dtype=torch.bool)
            train = features, mask, torch.ones(4, 1)
            calibration = features, mask, torch.zeros(4, 1)
            budget = {"head_batch_size": 2, "max_epochs": 2, "patience": 2}
            with patch.object(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor):
                for _ in range(2):
                    epoch = context32.fit_warm(
                        model, optimizer, train, calibration, Guard(), folder, "fixture", budget)
                    self.assertEqual(epoch, 0)
                    torch.testing.assert_close(model.output.bias, torch.tensor([-4.]), atol=0, rtol=0)
            state = context32.runner.load_tensor(folder / "last.pt")
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["best_epoch"], 0)
