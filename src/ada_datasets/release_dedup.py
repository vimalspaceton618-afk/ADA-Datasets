"""Disk-backed whole-corpus deduplication and split assignment."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import groupby
import json
from operator import itemgetter
from pathlib import Path
import sqlite3

from .core import CurationConfig, NearIndex, choose_split, digest, jaccard, shingles, write_jsonl


MAX_BAND_DOCUMENTS = 2_000
MAX_CANDIDATE_PAIRS = 10_000_000
CORPUS_INDEX_VERSION = 1
_APPLICATION_ID = 0x41444149  # ADAI


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def _candidates(path: Path) -> Iterator[tuple[int, bytes]]:
    with path.open("rb") as source:
        offset = 0
        for raw in source:
            yield offset, raw
            offset += len(raw)


class CorpusIndex:
    """External-memory merge of checksummed worker outputs in input order."""

    def __init__(self, path: Path, config: CurationConfig, *, scratch_path: Path | None = None):
        self.config = config
        self._task_directories: tuple[Path, ...] = ()
        self._input_hashes: tuple[str, ...] = ()
        self.db = sqlite3.connect(path)
        try:
            self.db.execute("ATTACH DATABASE ? AS scratch", (str(scratch_path) if scratch_path else "",))
            self.db.executescript(f"""
                PRAGMA temp_store=FILE;
                PRAGMA application_id={_APPLICATION_ID};
                CREATE TABLE document (
                    seq INTEGER PRIMARY KEY, input_index INTEGER NOT NULL,
                    byte_offset INTEGER NOT NULL, candidate_sha TEXT NOT NULL, family TEXT NOT NULL,
                    line INTEGER NOT NULL, line_sha TEXT NOT NULL, source_id TEXT NOT NULL,
                    reason TEXT, split TEXT, group_sha TEXT
                );
                CREATE INDEX document_split ON document (split, seq);
                CREATE TABLE alias (id_hash TEXT, sha TEXT, PRIMARY KEY(id_hash, sha));
                CREATE TABLE scratch.document_terms (seq INTEGER PRIMARY KEY, terms TEXT NOT NULL);
                CREATE TABLE scratch.first_id (id TEXT PRIMARY KEY);
                CREATE TABLE scratch.exact (partition TEXT, sha TEXT, seq INTEGER,
                                            PRIMARY KEY(partition, sha));
                CREATE TABLE scratch.band (band INTEGER, key TEXT, seq INTEGER,
                                           PRIMARY KEY (band, key, seq));
                CREATE TABLE scratch.checked_pair (a INTEGER, b INTEGER, PRIMARY KEY(a, b));
                CREATE TABLE scratch.document_parent (node INTEGER PRIMARY KEY, parent INTEGER);
                CREATE TABLE scratch.family_parent (node TEXT PRIMARY KEY, parent TEXT);
                CREATE TABLE scratch.forbidden (kind TEXT, hash TEXT, PRIMARY KEY(kind, hash));
            """)
        except BaseException:
            self.db.close()
            raise

    @classmethod
    def open_read_only(
        cls, path: Path, task_directories: list[Path], input_hashes: list[str],
    ) -> CorpusIndex:
        instance = cls.__new__(cls)
        instance._task_directories = tuple(task_directories)
        instance._input_hashes = tuple(input_hashes)
        instance.db = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            instance.db.execute("PRAGMA trusted_schema=OFF")
            instance.db.execute("PRAGMA query_only=ON")
            application_id, = instance.db.execute("PRAGMA application_id").fetchone()
            version, = instance.db.execute("PRAGMA user_version").fetchone()
            if application_id != _APPLICATION_ID or version != CORPUS_INDEX_VERSION:
                raise ValueError("invalid sealed corpus index format")
            columns = {
                "document": (
                    "seq", "input_index", "byte_offset", "candidate_sha", "family", "line",
                    "line_sha", "source_id", "reason", "split", "group_sha",
                ),
                "alias": ("id_hash", "sha"),
            }
            tables = dict(instance.db.execute("SELECT name,type FROM sqlite_schema WHERE type='table'"))
            if tables != dict.fromkeys(columns, "table") or any(
                tuple(row[1] for row in instance.db.execute(f"PRAGMA table_info({table})")) != expected
                for table, expected in columns.items()
            ):
                raise ValueError("invalid sealed corpus index schema")
        except BaseException:
            instance.db.close()
            raise
        return instance

    def __enter__(self) -> CorpusIndex:
        return self

    def __exit__(self, *_exc) -> None:
        self.db.close()

    def _root(self, table: str, node):
        parents = []
        parent, = self.db.execute(f"SELECT parent FROM {table} WHERE node=?", (node,)).fetchone()
        while parent != node:
            parents.append(node)
            node = parent
            parent, = self.db.execute(f"SELECT parent FROM {table} WHERE node=?", (node,)).fetchone()
        self.db.executemany(f"UPDATE {table} SET parent=? WHERE node=?",
                            ((node, child) for child in parents))
        return node

    def _join(self, table: str, left, right) -> None:
        a, b = sorted((self._root(table, left), self._root(table, right)))
        if a != b:
            self.db.execute(f"UPDATE {table} SET parent=? WHERE node=?", (a, b))

    def ingest(self, task_directories: list[Path], input_hashes: list[str]) -> None:
        self._task_directories = tuple(task_directories)
        self._input_hashes = tuple(input_hashes)
        for directory in task_directories:
            for row in _rows(directory / "suppression.jsonl"):
                self.db.executemany(
                    "INSERT OR IGNORE INTO forbidden VALUES (?, ?)", row.items()
                )
        if self.db.execute(
            "SELECT 1 FROM forbidden WHERE kind='doc_id_sha256' LIMIT 1"
        ).fetchone():
            for directory in task_directories:
                for row in _rows(directory / "candidates.jsonl"):
                    self.db.execute("""
                        INSERT OR IGNORE INTO forbidden
                        SELECT 'sha256', ? FROM forbidden
                        WHERE kind='doc_id_sha256' AND hash=?
                    """, (row["sha256"], digest(row["id"].encode())))
        hasher = NearIndex(Path(":memory:"), self.config.seed)
        try:
            for input_index, directory in enumerate(task_directories):
                for offset, raw in _candidates(directory / "candidates.jsonl"):
                    self._add(json.loads(raw), input_index, offset, digest(raw), hasher)
                self.db.commit()
        finally:
            hasher.close()

    def _add(
        self, row: dict, input_index: int, offset: int, candidate_sha: str, hasher: NearIndex,
    ) -> None:
        sha, doc_id = row["sha256"], row["id"]
        id_hash = digest(doc_id.encode())
        family = digest(json.dumps(
            [row["source_id"], row["family_id"]], ensure_ascii=False, separators=(",", ":")
        ).encode())
        self.db.execute("INSERT OR IGNORE INTO alias VALUES (?, ?)", (id_hash, sha))
        blocked = self.db.execute(
            "SELECT 1 FROM forbidden WHERE (kind='doc_id_sha256' AND hash=?) "
            "OR (kind='sha256' AND hash=?)", (id_hash, sha)
        ).fetchone()
        reason = "record_opt_out" if blocked else None
        if reason is None and not self.db.execute(
                "INSERT OR IGNORE INTO first_id VALUES (?)", (doc_id,)).rowcount:
            reason = "duplicate_document_id"
        seq = self.db.execute(
            """INSERT INTO document(
                input_index,byte_offset,candidate_sha,family,line,line_sha,source_id,reason
            ) VALUES (?,?,?,?,?,?,?,?)""",
            (input_index, offset, candidate_sha, family, row["line"], row["input_line_sha256"],
             row["source_id"], reason),
        ).lastrowid
        if reason:
            return
        self.db.execute("INSERT INTO document_parent VALUES (?, ?)", (seq, seq))
        self.db.execute("INSERT OR IGNORE INTO family_parent VALUES (?, ?)", (family, family))
        partition = sha[:2]
        if not self.db.execute(
            "INSERT OR IGNORE INTO exact VALUES (?,?,?)", (partition, sha, seq)
        ).rowcount:
            earlier, = self.db.execute(
                "SELECT seq FROM exact WHERE partition=? AND sha=?", (partition, sha)
            ).fetchone()
            self._join("document_parent", earlier, seq)
            self.db.execute("UPDATE document SET reason='duplicate_exact' WHERE seq=?", (seq,))
            return
        items = shingles(row["text"])
        if items:
            self.db.execute("INSERT INTO document_terms VALUES (?, ?)",
                            (seq, json.dumps(sorted(items), ensure_ascii=False)))
            self.db.executemany("INSERT INTO band VALUES (?,?,?)",
                                ((band, key, seq) for band, key in hasher.bands(hasher.signature(items))))

    def assign(self) -> None:
        overloaded = self.db.execute(
            "SELECT 1 FROM band GROUP BY band,key HAVING count(*) > ? LIMIT 1",
            (MAX_BAND_DOCUMENTS,)
        ).fetchone()
        if overloaded:
            raise ValueError("deduplication band exceeds the safe candidate limit")
        pairs = self.db.execute("""
            SELECT left.seq, right.seq FROM band AS left
            JOIN band AS right ON right.band=left.band AND right.key=left.key AND right.seq>left.seq
            ORDER BY left.band,left.key,left.seq,right.seq
        """)
        count = 0
        for a, b in pairs:
            if not self.db.execute(
                "INSERT OR IGNORE INTO checked_pair VALUES (?,?)", (a, b)
            ).rowcount:
                continue
            count += 1
            if count > MAX_CANDIDATE_PAIRS:
                raise ValueError("deduplication exceeds the safe candidate pair limit")
            if self._root("document_parent", a) == self._root("document_parent", b):
                continue
            left, right = (frozenset(json.loads(raw)) for raw, in self.db.execute(
                "SELECT terms FROM document_terms WHERE seq IN (?,?) ORDER BY seq", (a, b)
            ))
            if jaccard(left, right) >= self.config.min_near_jaccard:
                self._join("document_parent", a, b)
        for seq, family, reason in self.db.execute(
            "SELECT seq,family,reason FROM document JOIN document_parent ON seq=node ORDER BY seq"
        ):
            representative = self._root("document_parent", seq)
            if representative != seq:
                first_family, = self.db.execute(
                    "SELECT family FROM document WHERE seq=?", (representative,)
                ).fetchone()
                self._join("family_parent", family, first_family)
                if reason is None:
                    self.db.execute("UPDATE document SET reason='duplicate_near' WHERE seq=?", (seq,))
        for seq, family in self.db.execute("SELECT seq,family FROM document WHERE reason IS NULL"):
            group = self._root("family_parent", family)
            self.db.execute("UPDATE document SET split=?,group_sha=? WHERE seq=?",
                            (choose_split(group, self.config.seed), group, seq))
        self.db.commit()

    def seal(self) -> None:
        """Detach build-only state before the immutable index is published."""
        self.db.execute("DETACH DATABASE scratch")
        self.db.execute(f"PRAGMA user_version={CORPUS_INDEX_VERSION}")

    def rows(self, split: str) -> Iterator[dict]:
        rows = self.db.execute("""
            SELECT input_index,byte_offset,candidate_sha,group_sha
            FROM document WHERE split=? ORDER BY seq
        """, (split,))
        for input_index, group in groupby(rows, key=itemgetter(0)):
            candidates = self._task_directories[input_index] / "candidates.jsonl"
            with candidates.open("rb") as source:
                for _, offset, candidate_sha, group_sha in group:
                    source.seek(offset)
                    raw = source.readline()
                    if digest(raw) != candidate_sha:
                        raise ValueError("worker candidate changed after corpus indexing")
                    yield {
                        **json.loads(raw), "input_index": input_index,
                        "input_sha256": self._input_hashes[input_index],
                        "split": split, "group_sha256": group_sha,
                    }

    def write_audit(self, audit, directories: list[Path], aliases: Path) -> None:
        for input_index, directory in enumerate(directories):
            for row in _rows(directory / "audit.jsonl"):
                write_jsonl(audit, {**row, "input_index": input_index})
        for input_index, line, line_sha, source_id, reason in self.db.execute("""
            SELECT input_index,line,line_sha,source_id,reason
            FROM document WHERE reason IS NOT NULL ORDER BY seq
        """):
            write_jsonl(audit, {
                "input_index": input_index, "line": line,
                "input_line_sha256": line_sha, "source_id": source_id,
                "decision": "rejected", "reason": reason,
            })
        with aliases.open("w", encoding="utf-8") as stream:
            for id_hash, sha in self.db.execute("SELECT id_hash,sha FROM alias ORDER BY id_hash,sha"):
                write_jsonl(stream, {"doc_id_sha256": id_hash, "sha256": sha})
