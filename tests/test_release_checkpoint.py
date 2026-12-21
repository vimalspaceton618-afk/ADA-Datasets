"""Exercise durable coordinator recovery with the offline release fixture."""

from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ada_datasets.release_dedup import CorpusIndex


FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "make_release_fixture.py"


@unittest.skipUnless(
    sys.platform == "linux"
    and importlib.util.find_spec("pyarrow")
    and importlib.util.find_spec("tokenizers"),
    "the checkpoint integration requires Linux and the release extras",
)
class ReleaseCheckpointTest(unittest.TestCase):
    def setUp(self):
        from ada_datasets import release

        self.release = release
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        fixture = self.root / "fixture"
        subprocess.run(
            [sys.executable, str(FIXTURE), "--output-dir", str(fixture)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.recipe = fixture / "recipe.json"
        self.work = self.root / "work"
        self.output = self.root / "published"

    def _checkpoints(self):
        return set((self.work / "corpus-checkpoints").glob("v1-*"))

    def _checkpoint(self):
        checkpoints = self._checkpoints()
        self.assertEqual(len(checkpoints), 1)
        return checkpoints.pop()

    def _interrupt_packing(self):
        def interrupted_pack(stage, *_args, **_kwargs):
            (stage / "incomplete-packing-output").write_bytes(b"incomplete")
            raise RuntimeError("packing interrupted")

        with patch("ada_datasets.release_pack.pack_release", side_effect=interrupted_pack):
            with self.assertRaisesRegex(RuntimeError, "packing interrupted"):
                self.release.run_release(self.recipe, self.work, self.output)
        self.assertFalse(self.output.exists())
        return self._checkpoint()

    def _assert_published_clean(self, output):
        manifest_path = output / "manifest.json"
        raw_manifest = manifest_path.read_bytes()
        manifest = json.loads(raw_manifest)
        paths = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        self.assertEqual(paths, {"manifest.json", *manifest["artifacts"]})
        verified = self.release.verify_release(output, sha256(raw_manifest).hexdigest())
        self.assertTrue(verified["valid"])
        return paths

    def test_pack_retry_reuses_dedup_and_matches_clean_release(self):
        checkpoint = self._interrupt_packing()
        original_receipt = (checkpoint / "receipt.json").read_bytes()
        original_index = (checkpoint / "index.sqlite").read_bytes()
        self.assertNotIn(b"A traveling library leaves its depot", original_index)
        self.assertNotIn(b"fictional-contact@example.invalid", original_index)

        with patch.object(CorpusIndex, "assign", side_effect=AssertionError("dedup reran")):
            resumed = self.release.run_release(self.recipe, self.work, self.output, workers=0)

        clean = self.root / "fresh"
        expected = self.release.run_release(self.recipe, self.root / "fresh-work", clean)
        self.assertEqual(resumed["corpus_checkpoint"], "reused")
        self.assertEqual(expected["corpus_checkpoint"], "built")
        self.assertEqual(resumed["manifest_sha256"], expected["manifest_sha256"])
        self.assertEqual((checkpoint / "receipt.json").read_bytes(), original_receipt)
        self.assertEqual((checkpoint / "index.sqlite").read_bytes(), original_index)
        for name in self._assert_published_clean(self.output):
            self.assertEqual((self.output / name).read_bytes(), (clean / name).read_bytes(), name)

        with patch("ada_datasets.release_pack.pack_release") as pack:
            repeated = self.release.run_release(self.recipe, self.work, self.output, workers=0)
        pack.assert_not_called()
        self.assertEqual(repeated["corpus_checkpoint"], "skipped")
        self.assertEqual(repeated["manifest_sha256"], resumed["manifest_sha256"])

    def test_corrupt_checkpoint_rebuilds_from_valid_workers(self):
        checkpoint = self._interrupt_packing()
        index_path = checkpoint / "index.sqlite"
        with index_path.open("ab") as index:
            index.write(b"corrupt checkpoint fixture")

        assign = CorpusIndex.assign
        with patch.object(CorpusIndex, "assign", autospec=True, side_effect=assign) as rebuild:
            result = self.release.run_release(self.recipe, self.work, self.output, workers=0)
        rebuild.assert_called_once()
        self.assertEqual(result["corpus_checkpoint"], "built")
        receipt = json.loads((self._checkpoint() / "receipt.json").read_bytes())
        self.assertEqual(receipt["index_sha256"], sha256(index_path.read_bytes()).hexdigest())
        self._assert_published_clean(self.output)

    def test_corrupt_worker_receipt_blocks_reuse_of_valid_checkpoint(self):
        self._interrupt_packing()
        receipt_path = self.work / "task-0000000" / "receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["artifacts"]["candidates.jsonl"] = "0" * 64
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

        with (
            patch.object(CorpusIndex, "assign") as assign,
            patch("ada_datasets.release_pack.pack_release") as pack,
        ):
            with self.assertRaisesRegex(ValueError, "corrupt receipt"):
                self.release.run_release(self.recipe, self.work, self.output, workers=0)
        assign.assert_not_called()
        pack.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_changed_valid_worker_receipt_rekeys_checkpoint(self):
        original = self._interrupt_packing()
        receipt_path = self.work / "task-0000000" / "receipt.json"
        candidates = receipt_path.with_name("candidates.jsonl")
        receipt = json.loads(receipt_path.read_bytes())
        original_rows = candidates.read_bytes().splitlines(keepends=True)
        # Equivalent JSON data with new byte offsets requires a new index.
        candidate_bytes = b"".join(b" " + row for row in original_rows)
        candidates.write_bytes(candidate_bytes)
        receipt["artifacts"]["candidates.jsonl"] = sha256(candidate_bytes).hexdigest()
        receipt_bytes = json.dumps(receipt).encode()
        receipt_path.write_bytes(receipt_bytes)

        assign = CorpusIndex.assign
        with patch.object(CorpusIndex, "assign", autospec=True, side_effect=assign) as rebuild:
            updated = self.release.run_release(self.recipe, self.work, self.output, workers=0)
        rebuild.assert_called_once()
        self.assertEqual(updated["corpus_checkpoint"], "built")
        new_checkpoints = self._checkpoints() - {original}
        self.assertEqual(len(new_checkpoints), 1)
        bound = json.loads((new_checkpoints.pop() / "receipt.json").read_bytes())
        self.assertEqual(bound["receipt_sha256"][0], sha256(receipt_bytes).hexdigest())
        self._assert_published_clean(self.output)

    def test_interrupted_dedup_has_no_completed_checkpoint(self):
        with patch.object(CorpusIndex, "assign", side_effect=RuntimeError("dedup interrupted")):
            with self.assertRaisesRegex(RuntimeError, "dedup interrupted"):
                self.release.run_release(self.recipe, self.work, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self._checkpoints())

        self.release.run_release(self.recipe, self.work, self.output, workers=0)
        self._checkpoint()
        self._assert_published_clean(self.output)


if __name__ == "__main__":
    unittest.main()
