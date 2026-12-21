"""Verify one terminal decision for every physical line of a release input."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from typing import TextIO

from .core import write_jsonl
from .training import artifact_path, is_sha256


COVERAGE_FIELD = "input_decision_coverage"
COVERAGE_VERSION = 1
BUDGET_AUDIT = "budget-audit.jsonl"
AUDIT = "audit.jsonl"
_BUDGET_DECISION = "budget_excluded"
_BUDGET_REASON = "token_budget"
_SOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_REASON = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_MAX_SQLITE_INTEGER = 2**63 - 1
_MAX_AUDIT_LINE = 1024
_AUDIT_KEYS = {"input_index", "line", "input_line_sha256", "source_id", "decision", "reason"}


def write_budget_exclusion(stream: TextIO, row: dict) -> None:
    write_jsonl(stream, {
        "input_index": row["input_index"],
        "line": row["line"],
        "input_line_sha256": row["input_line_sha256"],
        "source_id": row["source_id"],
        "decision": _BUDGET_DECISION,
        "reason": _BUDGET_REASON,
    })


def _unique_keys(items: list[tuple[str, object]]) -> dict:
    row = dict(items)
    if len(row) != len(items):
        raise ValueError("duplicate fields in release audit record")
    return row


class DecisionCoverage:
    """Build the coverage index in the pack verifier's temporary SQLite DB."""

    def __init__(self, db: sqlite3.Connection, directory: Path, manifest: dict):
        if type(manifest.get(COVERAGE_FIELD)) is not int or manifest[COVERAGE_FIELD] != COVERAGE_VERSION:
            raise ValueError("unsupported input decision coverage version")
        recipe = manifest.get("recipe")
        counts = manifest.get("input_line_counts")
        inputs = recipe.get("inputs") if isinstance(recipe, dict) else None
        if (not isinstance(inputs, list) or not inputs or not isinstance(counts, list) or
                len(inputs) != len(counts) or any(
                    type(count) is not int or not 0 <= count <= _MAX_SQLITE_INTEGER for count in counts
                ) or any(not isinstance(pin, dict) or not is_sha256(pin.get("sha256")) for pin in inputs)):
            raise ValueError("invalid release decision coverage input metadata")
        self.input_indices = {pin["sha256"]: index for index, pin in enumerate(inputs)}
        if len(inputs) != len(self.input_indices):
            raise ValueError("decision coverage requires unique input shard digests")
        self.input_pins = inputs
        self.expected_counts = counts
        self.observed_counts = [0] * len(counts)
        self.db = db
        db.execute("""
            CREATE TABLE decision_position (
                input_index INTEGER, line INTEGER, line_sha256 BLOB NOT NULL,
                PRIMARY KEY(input_index, line)
            ) WITHOUT ROWID
        """)
        totals = manifest.get("totals")
        declaration = totals.get("rejection_reasons") if isinstance(totals, dict) else None
        if not isinstance(declaration, dict):
            raise ValueError("missing release rejection totals")
        self.rejection_reasons: Counter[str] = Counter()
        self._read_audit(directory, manifest, AUDIT, declaration)
        budget_count = self._read_audit(directory, manifest, BUDGET_AUDIT, {})
        composition = manifest.get("composition")
        reported_budget_count = composition.get("budget_excluded_documents") if isinstance(composition, dict) else None
        if type(reported_budget_count) is not int or budget_count != reported_budget_count:
            raise ValueError("budget exclusions do not reconcile with the release composition")

    def _add_position(self, input_index: object, line: object, line_hash: object) -> None:
        if (type(input_index) is not int or not 0 <= input_index < len(self.expected_counts) or
                type(line) is not int or not 1 <= line <= self.expected_counts[input_index] or
                not is_sha256(line_hash)):
            raise ValueError("invalid input line identity in release decision")
        try:
            self.db.execute("INSERT INTO decision_position VALUES (?, ?, ?)",
                            (input_index, line, bytes.fromhex(line_hash)))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate input line decision in release") from exc
        self.observed_counts[input_index] += 1

    def _read_audit(self, directory: Path, manifest: dict, name: str, reasons: dict) -> int:
        checksum = manifest["artifacts"].get(name)
        if not is_sha256(checksum):
            raise ValueError("release audit is missing its declared digest")
        budget = name == BUDGET_AUDIT
        expected_decision = _BUDGET_DECISION if budget else "rejected"
        digest = sha256()
        count = 0
        with artifact_path(directory, name).open("rb") as stream:
            while line := stream.readline(_MAX_AUDIT_LINE + 1):
                if len(line) > _MAX_AUDIT_LINE:
                    raise ValueError("oversized release audit record")
                digest.update(line)
                row = json.loads(line, object_pairs_hook=_unique_keys)
                if not isinstance(row, dict) or set(row) != _AUDIT_KEYS or row["decision"] != expected_decision:
                    raise ValueError("audit contains an invalid or unsafe record")
                source, reason = row["source_id"], row["reason"]
                valid_source = not budget if source is None else isinstance(source, str) and _SOURCE.fullmatch(source)
                if (not valid_source or not isinstance(reason, str) or not _REASON.fullmatch(reason) or
                        (reason == _BUDGET_REASON) != budget or (not budget and reason not in reasons)):
                    raise ValueError("audit contains an invalid or unsafe record")
                self._add_position(row["input_index"], row["line"], row["input_line_sha256"])
                if not budget:
                    self.rejection_reasons[reason] += 1
                count += 1
        if digest.hexdigest() != checksum:
            raise ValueError(f"release artifact digest mismatch: {name}")
        return count

    def accept(self, row: dict) -> None:
        self._add_position(self.input_indices.get(row["input_sha256"]), row["line"], row["input_line_sha256"])

    def verify(self, input_paths: Sequence[Path] | None = None) -> dict[str, int]:
        if self.observed_counts != self.expected_counts:
            raise ValueError("missing input line decision in release")
        if input_paths is not None:
            from .release_replay import verify_input_replay

            positions = self.db.execute("""
                SELECT input_index, line, lower(hex(line_sha256))
                FROM decision_position ORDER BY input_index, line
            """)
            verify_input_replay(input_paths, self.input_pins, positions)
        return dict(self.rejection_reasons)
