"""Synthetic ADA pilot checks. No model weights or network access required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ada_datasets.pilot import build_pair, equal_caps, project_exposure
from ada_datasets.release_governance import initialize_registry
from examples.make_release_fixture import make_fixture


class PilotTests(unittest.TestCase):
    def test_minimum_pool_and_invalid_controls(self):
        self.assertEqual(equal_caps({"en": 47, "ta": 16, "hi": 38}),
                         {"en": 16, "ta": 16, "hi": 16})
        for bad in ({"en": 9}, {"en": 7, "hi": 0, "ta": 3},
                    {"en": True, "hi": 2, "ta": 4}, {"en": 1, "hi": 2, "ta": 3, "xx": 4}):
            with self.assertRaises(ValueError):
                equal_caps(bad)

    def test_quota_crosses_document_and_epoch_boundaries(self):
        release = Mock()
        release.special_tokens = {"<|bos|>": 1}
        release.manifest = {
            "splits": {"train": {"block_count": 2}},
            "composition": {"splits": {"train": {"language": {
                "en": {"active_targets": 2}, "ta": {"active_targets": 2},
            }}}},
        }
        # BOS=1, EOS=2, PAD=0. A BOS at the end of row one is shared
        # context in row two. It must advance the language only once.
        a = {"input_ids": [1, 7, 2, 1], "loss_mask": [True, True, False]}
        b = {"input_ids": [1, 9, 2, 0], "loss_mask": [True, True, False]}
        release.next_batch.side_effect = [([a, b, a], {}), ([b, a, b], {})]

        def labels(_):
            yield from ("en", "ta")

        with patch("ada_datasets.pilot._languages", labels):
            projection = project_exposure(release, steps=2, batch_size=3, quota=3)
        self.assertEqual(projection["scheduled_targets"], {"en": 3, "ta": 3})
        self.assertEqual(projection["skipped_by_quota"], {"en": 3, "ta": 3})
        self.assertEqual(projection["repeated_blocks"], 4)
        release.check_active.assert_called_once()

    def test_capped_input_rejected_before_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = {"token_budgets": {"en": 10}, "release_use": "internal"}
            with patch("ada_datasets.pilot.load_recipe", return_value=recipe):
                with self.assertRaisesRegex(ValueError, "empty token_budgets"):
                    build_pair(root / "recipe", root / "out", root / "registry", steps=1, batch_size=1)
            self.assertFalse((root / "out").exists())

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") and importlib.util.find_spec("tokenizers"),
                         "optional release dependencies are required")
    def test_real_packing_and_missing_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = make_fixture(root / "fixture")
            status = root / "status.json"
            initialize_registry(status)
            out = root / "pair"
            # One block is too short to reach every synthetic train document.
            report = build_pair(recipe, out, status, steps=1, batch_size=1,
                                device="cpu", model_profile="smoke")
            self.assertEqual(json.loads((out / "pair.json").read_text()), report)
            self.assertNotIn(str(root), json.dumps(report))
            self.assertFalse(report["coverage_complete"])
            plan = report["plan"]
            exposure = plan["projected_exposure"]
            self.assertEqual(report["treatment_caps"], equal_caps(exposure["control"]["available_targets"]))
            for arm in ("control", "treatment"):
                self.assertEqual(sum(exposure[arm]["scheduled_targets"].values()),
                                 plan["training_active_targets_per_arm"])
            for lang, cap in report["treatment_caps"].items():
                used = exposure["treatment"]["available_targets"].get(lang, 0)
                self.assertGreaterEqual(cap, used)
                self.assertEqual(cap - used, report["unused_caps"][lang])
            with self.assertRaises(FileExistsError):
                build_pair(recipe, out, status, steps=1, batch_size=1)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") and importlib.util.find_spec("tokenizers"),
                         "optional release dependencies are required")
    def test_pilot_fixture_covers_all_languages_and_repeats(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture = root / "fixture"
            status = root / "status.json"
            script = Path(__file__).resolve().parents[1] / "examples" / "make_release_fixture.py"
            subprocess.run([sys.executable, str(script), "--pilot", "--output-dir", str(fixture)],
                           check=True)
            subprocess.run(["ada-curate", "governance", "--status", str(status), "init"], check=True)
            run = subprocess.run([
                sys.executable, "-m", "ada_datasets.pilot",
                "--recipe", str(fixture / "recipe.json"), "--status-registry", str(status),
                "--output-dir", str(root / "pair"), "--steps", "64", "--batch-size", "2",
                "--device", "cpu", "--model-profile", "smoke",
            ], check=True, stdout=subprocess.PIPE, text=True)
            report = json.loads(run.stdout)
            self.assertEqual(json.loads((root / "pair" / "pair.json").read_text()), report)
            self.assertTrue(report["coverage_complete"], report)
            plan = report["plan"]
            for exposure in plan["projected_exposure"].values():
                self.assertGreater(exposure["repeated_blocks"], 0)
                self.assertEqual(set(exposure["scheduled_targets"]), {"en", "ta", "hi"})
                self.assertEqual(sum(exposure["scheduled_targets"].values()),
                                 plan["training_active_targets_per_arm"])
