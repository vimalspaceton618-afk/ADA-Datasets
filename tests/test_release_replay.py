from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from ada_datasets.cli import main
from ada_datasets.release import run_release
from ada_datasets.release_replay import verify_input_replay
from examples.make_release_fixture import make_fixture


class ReplayStreamTest(unittest.TestCase):
    def test_physical_bytes_empty_shards_and_wide_lines(self):
        with tempfile.TemporaryDirectory() as root:
            empty, data = (Path(root) / name for name in ("empty", "data"))
            empty.touch()
            lines = [b"\r\n", b"\xff" * (2 * 1024 * 1024) + b"\r\n", b"end"]
            data.write_bytes(b"".join(lines))
            positions = [(1, n, sha256(raw).hexdigest()) for n, raw in enumerate(lines, 1)]
            paths = [empty, data]
            pins = [{"sha256": sha256(p.read_bytes()).hexdigest()} for p in paths]
            self.assertEqual(verify_input_replay(paths, pins, iter(positions)), 3)
            with self.assertRaisesRegex(ValueError, "beyond"):
                verify_input_replay(paths, pins, [*positions, positions[0]])
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify_input_replay(paths, [pins[0], pins[0]], positions)


@unittest.skipUnless(
    importlib.util.find_spec("pyarrow") and importlib.util.find_spec("tokenizers"),
    "release extras required",
)
class ReplayCLITest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.recipe = make_fixture(root / "input")
        recipe = json.loads(self.recipe.read_bytes())
        recipe["token_budgets"] = {"en": 0}
        self.recipe.write_text(json.dumps(recipe), encoding="utf-8")
        self.release = root / "release"
        run_release(self.recipe, root / "work", self.release)
        self.manifest_path = self.release / "manifest.json"

    def verify(self, *, replay=True, success=True):
        manifest_hash = sha256(self.manifest_path.read_bytes()).hexdigest()
        args = ["verify", "--output", str(self.release), "--expected-manifest-sha256", manifest_hash]
        if replay:
            args.extend(["--recipe", str(self.recipe)])
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(args)
        combined = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn("fictional-contact@example.invalid", combined)
        self.assertEqual(status, 0 if success else 2, combined)
        return json.loads(stdout.getvalue()) if success else stderr.getvalue()

    def test_cli_replays_accepted_rejected_and_budget_excluded(self):
        manifest = json.loads(self.manifest_path.read_bytes())
        self.assertTrue(all(manifest["totals"][key] > 0 for key in ("accepted", "rejected", "budget_excluded")))
        result = self.verify()
        self.assertEqual(result["verified_input_lines"], manifest["totals"]["input_lines"])

        # All artifact checksums and decision positions still agree. Only the
        # original input can disprove the substituted line digest.
        audit = self.release / "budget-audit.jsonl"
        rows = [json.loads(line) for line in audit.read_bytes().splitlines()]
        rows[0]["input_line_sha256"] = "0" * 64
        audit.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest["artifacts"][audit.name] = sha256(audit.read_bytes()).hexdigest()
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(self.verify(replay=False)["valid"])
        self.assertIn("input replay decision mismatch", self.verify(success=False))

    def test_changed_recipe_or_source_is_rejected(self):
        original = self.recipe.read_bytes()
        recipe = json.loads(original)
        recipe["sequence_length"] += 1
        self.recipe.write_text(json.dumps(recipe), encoding="utf-8")
        self.assertIn("recipe", self.verify(success=False))
        self.recipe.write_bytes(original)
        source = self.recipe.parent / recipe["inputs"][0]["path"]
        source.write_bytes(b" " + source.read_bytes())
        self.assertIn("input replay", self.verify(success=False))

    def test_legacy_release_does_not_claim_verified_inputs(self):
        manifest = json.loads(self.manifest_path.read_bytes())
        del manifest["input_decision_coverage"]
        del manifest["artifacts"]["budget-audit.jsonl"]
        (self.release / "budget-audit.jsonl").unlink()
        manifest["curator_version"] = "0.4.0"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertNotIn("verified_input_lines", self.verify(replay=False))
        self.verify(success=False)
