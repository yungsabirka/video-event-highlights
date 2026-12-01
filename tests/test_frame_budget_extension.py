"""Time-cap extensions preserve artifact IDs and reject research changes."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_frame_full as experiment


class BudgetExtensionTests(unittest.TestCase):
    def test_extension_preserves_id_but_rejects_training_changes_and_bad_archive(self):
        scratch = ROOT / ".cache/test-budget-extension"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            root = Path(temporary)
            work = root / "work"
            script = root / "scripts/run_sai_goal_frame_full.py"
            script.parent.mkdir()
            script.write_text("fixture", encoding="utf-8")
            budget = root / "budget.json"
            budget.write_text("{}", encoding="utf-8")
            old = {"budget": {"runtime_cap_seconds": 43200, "seed": 42}, "provenance": {
                "budget.json": "old", "scripts/run_sai_goal_frame_full.py": "old"}}
            original = root / "original.json"
            experiment.runner.atomic_json(original, old)
            identity = experiment.audio.baseline.extractors.identity(old)
            change = {"original_plan": "original.json", "original_plan_sha256": experiment.runner.digest(original),
                      "artifact_identity": identity, "new_limit_seconds": 57600}
            experiment.runner.atomic_json(work / "budget-extension.json", change)
            new = deepcopy(old)
            new["budget"]["runtime_cap_seconds"] = 57600
            new["provenance"] = {"budget.json": experiment.runner.digest(budget),
                                  "scripts/run_sai_goal_frame_full.py": experiment.runner.digest(script)}
            with patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", work), patch.object(experiment, "BUDGET", budget):
                self.assertEqual(experiment.execution_identity(new), identity)
                altered = deepcopy(new)
                altered["budget"]["seed"] = 43
                with self.assertRaisesRegex(ValueError, "only change"):
                    experiment.execution_identity(altered)
                original.write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "archive changed"):
                    experiment.execution_identity(new)

    def test_unextended_protocol_uses_original_identity(self):
        scratch = ROOT / ".cache/test-budget-extension"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary, patch.object(experiment, "WORK", Path(temporary)):
            self.assertEqual(experiment.execution_identity({"fixture": True}), experiment.audio.baseline.extractors.identity({"fixture": True}))
