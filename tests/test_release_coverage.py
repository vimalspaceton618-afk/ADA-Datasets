"""Release verification requires one disposition per physical input line."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from ada_datasets.release import run_release, verify_release
from ada_datasets.training import TrainingRelease


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "make_release_fixture.py"
BUDGET_AUDIT = "budget-audit.jsonl"
DECISION_FIELDS = {"input_index", "line", "input_line_sha256", "source_id", "decision", "reason"}
POSITION_FIELDS = ("input_index", "line")
DOCUMENT_POSITION_FIELDS = ("input_sha256", "line")


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(
    importlib.util.find_spec("pyarrow") and importlib.util.find_spec("tokenizers"),
    "release extras are needed for the Parquet integration",
)
class ReleaseCoverageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.fixture = root / "fixture"
        subprocess.run(
            [sys.executable, str(FIXTURE), "--output-dir", str(self.fixture)],
            capture_output=True, check=True, timeout=60,
        )
        self.recipe_path = self.fixture / "recipe.json"
        self.recipe = json.loads(self.recipe_path.read_bytes())
        self.recipe["token_budgets"] = {"ta": 1, "hi/education": 0}
        self.recipe_path.write_bytes(_json_bytes(self.recipe))
        self.release = root / "release"
        self.original = run_release(self.recipe_path, root / "work", self.release)
        self.manifest_path = self.release / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_bytes())
        self.input_index = {pin["sha256"]: index for index, pin in enumerate(self.recipe["inputs"])}

    def _jsonl(self, name):
        return [json.loads(line) for line in (self.release / name).read_bytes().splitlines()]

    def _replace_jsonl(self, name, rows):
        self._replace_artifact(name, b"".join(_json_bytes(row) for row in rows))

    def _replace_artifact(self, name, contents):
        path = self.release / name
        path.write_bytes(contents)
        self.manifest["artifacts"][name] = _sha(path)

    def _document_artifacts(self):
        for split in self.manifest["splits"].values():
            yield from split["documents"]

    def _documents(self):
        from pyarrow import parquet

        for name in self._document_artifacts():
            yield from parquet.read_table(self.release / name).to_pylist()

    def _verify_rehashed_rejection(self, pattern):
        self.manifest_path.write_bytes(_json_bytes(self.manifest))
        pin = _sha(self.manifest_path)
        self.assertNotEqual(pin, self.original["manifest_sha256"])
        for name, checksum in self.manifest["artifacts"].items():
            self.assertEqual(_sha(self.release / name), checksum)
        with self.assertRaisesRegex(ValueError, pattern):
            verify_release(self.release, pin)

    def _drop_coverage_artifacts(self):
        del self.manifest["input_decision_coverage"]
        del self.manifest["artifacts"][BUDGET_AUDIT]
        (self.release / BUDGET_AUDIT).unlink()

    def test_acceptance_rejection_and_budget_exclusion_cover_exact_input_bytes(self):
        self.assertEqual(self.manifest["input_decision_coverage"], 1)
        self.assertEqual(self.manifest["totals"]["budget_excluded"], 2)
        expected = {}
        for index, pin in enumerate(self.recipe["inputs"]):
            with (self.fixture / pin["path"]).open("rb") as source:
                for line, data in enumerate(source, 1):
                    expected[index, line] = sha256(data).hexdigest()

        positions = {}
        for row in self._documents():
            key = self.input_index[row["input_sha256"]], row["line"]
            self.assertNotIn(key, positions)
            positions[key] = row["input_line_sha256"]

        for name, decision in (("audit.jsonl", "rejected"), (BUDGET_AUDIT, "budget_excluded")):
            rows = self._jsonl(name)
            if name == BUDGET_AUDIT:
                self.assertEqual(len(rows), 2)
                self.assertEqual({row["reason"] for row in rows}, {"token_budget"})
            for row in rows:
                self.assertEqual(set(row), DECISION_FIELDS)
                self.assertEqual(row["decision"], decision)
                key = row["input_index"], row["line"]
                self.assertNotIn(key, positions)
                positions[key] = row["input_line_sha256"]
        self.assertEqual(positions, expected)
        self.assertTrue(verify_release(self.release, self.original["manifest_sha256"])["valid"])

    def test_rehashed_rejection_does_not_hide_duplicate_and_omitted_positions(self):
        rows = self._jsonl("audit.jsonl")
        self.assertGreaterEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["input_line_sha256"], rows[1]["input_line_sha256"])
        rows[1].update({name: rows[0][name] for name in POSITION_FIELDS})
        self._replace_jsonl("audit.jsonl", rows)
        self._verify_rehashed_rejection("duplicate input line decision")

    def test_rehashed_rejection_cannot_overlap_accepted_position(self):
        accepted = next(self._documents())
        rows = self._jsonl("audit.jsonl")
        rows[0].update({
            "input_index": self.input_index[accepted["input_sha256"]],
            "line": accepted["line"],
            "input_line_sha256": accepted["input_line_sha256"],
        })
        self._replace_jsonl("audit.jsonl", rows)
        self._verify_rehashed_rejection("duplicate input line decision")

    def test_rehashed_parquet_cannot_reuse_an_accepted_position(self):
        from pyarrow import Table, parquet

        for name in self._document_artifacts():
            path = self.release / name
            table = parquet.read_table(path)
            if table.num_rows >= 2:
                break
        else:
            self.fail("the fixture has no document shard with two accepted rows")
        rows = table.to_pylist()
        rows[1].update({name: rows[0][name] for name in DOCUMENT_POSITION_FIELDS})
        parquet.write_table(Table.from_pylist(rows, schema=table.schema), path, compression="zstd")
        self.manifest["artifacts"][name] = _sha(path)
        self._verify_rehashed_rejection("duplicate input line decision")

    def test_rehashed_budget_audit_cannot_omit_an_exclusion(self):
        rows = self._jsonl(BUDGET_AUDIT)
        self.assertEqual(len(rows), 2)
        self._replace_jsonl(BUDGET_AUDIT, rows[:-1])
        self._verify_rehashed_rejection("budget exclusions do not reconcile")

    def test_rehashed_budget_exclusion_cannot_overlap_rejected_position(self):
        rejected = self._jsonl("audit.jsonl")[0]
        rows = self._jsonl(BUDGET_AUDIT)
        rows[0].update({name: rejected[name] for name in POSITION_FIELDS})
        self._replace_jsonl(BUDGET_AUDIT, rows)
        self._verify_rehashed_rejection("duplicate input line decision")

    def test_budget_audit_rejects_nonstandard_source_or_reason(self):
        rows = self._jsonl(BUDGET_AUDIT)
        for name, value in (("source_id", None), ("reason", "other_valid_reason")):
            with self.subTest(name=name):
                changed = {**rows[0], name: value}
                self._replace_jsonl(BUDGET_AUDIT, [changed, *rows[1:]])
                self._verify_rehashed_rejection("audit contains an invalid or unsafe record")

    def test_budget_audit_rejects_duplicate_json_fields(self):
        path = self.release / BUDGET_AUDIT
        corrupted = b'{"reason":"token_budget",' + path.read_bytes()[1:]
        self._replace_artifact(BUDGET_AUDIT, corrupted)
        self._verify_rehashed_rejection("duplicate fields in release audit record")

    def test_v05_snapshot_requires_coverage_metadata_even_after_rehash(self):
        self._drop_coverage_artifacts()
        self._verify_rehashed_rejection("missing input decision coverage declaration")

    def test_v04_snapshot_without_coverage_metadata_remains_readable(self):
        self._drop_coverage_artifacts()
        self.manifest["curator_version"] = "0.4.0"
        self.manifest["run_key"] = sha256(_json_bytes({
            "curator_version": "0.4.0",
            "recipe": self.manifest["recipe"],
            "parent": self.manifest["lineage"]["parent_manifest_sha256"],
            "effective_denylist": self.manifest["effective_denylist_sha256"],
        })).hexdigest()
        self.manifest_path.write_bytes(_json_bytes(self.manifest))
        pin = _sha(self.manifest_path)
        self.assertTrue(verify_release(self.release, pin)["valid"])
        with TrainingRelease(self.release, pin) as release:
            rows, _ = release.next_batch("train", release.cursor("train"), 1)
        self.assertEqual(len(rows), 1)
