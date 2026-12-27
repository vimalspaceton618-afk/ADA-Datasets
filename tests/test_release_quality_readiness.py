import unittest

from ada_datasets.release_intake import _words
from ada_datasets.release_quality import repetition_reason
from ada_datasets.release_readiness import require_evaluation_splits


class ReleaseQualityTest(unittest.TestCase):
    def test_extreme_repetition_across_scripts(self):
        for word in ("word", "சொல்", "शब्द"):
            with self.subTest(word=word):
                self.assertEqual(repetition_reason(_words(f"{word} " * 40 + "73")),
                                 "excessive_repetition")

    def test_repeated_phrase(self):
        words = _words("attention follows clear examples " * 10)
        self.assertEqual(repetition_reason(words), "excessive_repetition")

    def test_short_repetition_and_long_diverse_text_pass(self):
        self.assertIsNone(repetition_reason(_words("word " * 31)))
        self.assertIsNone(repetition_reason([f"word{i}" for i in range(60)]))


class ReleaseReadinessTest(unittest.TestCase):
    def test_requires_each_split_to_have_documents_and_targets(self):
        counts = {split: {"document_count": 1, "active_targets": 1}
                  for split in ("train", "validation", "test")}
        require_evaluation_splits(counts)
        counts["validation"]["active_targets"] = 0
        counts["test"]["document_count"] = 0
        with self.assertRaisesRegex(ValueError, "validation, test"):
            require_evaluation_splits(counts)


class ReleaseProfileIntegrationTest(unittest.TestCase):
    def test_recipe_pins_profile_and_audits_intake(self):
        from hashlib import sha256
        import importlib.util
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile

        if sys.platform != "linux" or not all(
            importlib.util.find_spec(x) for x in ("pyarrow", "tokenizers")
        ):
            self.skipTest("requires Linux and release extras")
        from ada_datasets.release import load_recipe, run_release, verify_release

        generator = Path(__file__).resolve().parents[1] / "examples/make_release_fixture.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw"
            subprocess.run([sys.executable, str(generator), "--output-dir", str(raw)],
                           check=True, capture_output=True, timeout=60)
            recipe = raw / "recipe.json"
            data = json.loads(recipe.read_text())
            repeated = {"id": "repeat", "text": "சொல் " * 40,
                        "language": "ta", "source_id": "ada-synthetic",
                        "license": "CC0-1.0", "rights_basis": "owned"}
            extra = raw / "extra.jsonl"
            body = (json.dumps(repeated, ensure_ascii=False) + "\n").encode()
            extra.write_bytes(body)
            data["inputs"].append({"path": extra.name, "sha256": sha256(body).hexdigest()})
            recipe.write_text(json.dumps(data))
            baseline = root / "baseline"
            run_release(recipe, root / "work-baseline", baseline)
            verify_release(baseline, recipe_path=recipe, require_evaluation_splits=True)
            self.assertNotIn("excessive_repetition", (baseline / "audit.jsonl").read_text())

            data["quality_profile"] = "multilingual-heuristic-v1"
            recipe.write_text(json.dumps(data))
            strict = root / "strict"
            run_release(recipe, root / "work-strict", strict)
            verify_release(strict, recipe_path=recipe, require_evaluation_splits=True)
            log = [json.loads(line) for line in (strict / "audit.jsonl").read_text().splitlines()]
            matches = [row for row in log if row["input_line_sha256"] == sha256(body).hexdigest()]
            self.assertEqual([row["reason"] for row in matches], ["excessive_repetition"])
            self.assertNotIn("சொல்", (strict / "audit.jsonl").read_text())

            manifest = json.loads((strict / "manifest.json").read_text())
            self.assertEqual(manifest["recipe"]["quality_profile"],
                             "multilingual-heuristic-v1")

            # A release may be integral and yet lack any training targets.
            data["token_budgets"] = {lang: 0 for lang in ("en", "ta", "hi")}
            recipe.write_text(json.dumps(data))
            limited = root / "limited"
            run_release(recipe, root / "work-limited", limited)
            self.assertTrue(verify_release(limited, recipe_path=recipe)["valid"])
            with self.assertRaisesRegex(ValueError, "evaluation-ready.*train"):
                verify_release(limited, recipe_path=recipe, require_evaluation_splits=True)

            data["quality_profile"] = "invalid-profile"
            recipe.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unsupported release quality_profile"):
                load_recipe(recipe)
