"""Compare verified release decision positions with private, byte-exact inputs."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from hashlib import sha256
from pathlib import Path

from .core import iter_hashed_lines


def verify_input_replay(
    input_paths: Sequence[Path], input_pins: Sequence[dict],
    positions: Iterable[tuple[int, int, str]],
) -> int:
    """Read inputs once, consuming decisions in (shard index, physical line) order."""
    if len(input_paths) != len(input_pins):
        raise ValueError("input replay requires one file per pinned shard")
    decisions = iter(positions)
    verified_lines = 0
    for index, (path, pin) in enumerate(zip(input_paths, input_pins)):
        shard_hash = sha256()
        with path.open("rb") as source:
            for line, (_, line_hash) in enumerate(
                iter_hashed_lines(source, 64 * 1024, input_hasher=shard_hash), 1
            ):
                if next(decisions, None) != (index, line, line_hash):
                    raise ValueError(f"input replay decision mismatch at shard {index}, line {line}")
                verified_lines += 1
        if shard_hash.hexdigest() != pin["sha256"]:
            raise ValueError(f"input replay digest mismatch for shard {index}")
    if next(decisions, None) is not None:
        raise ValueError("input replay has decisions beyond the pinned inputs")
    return verified_lines
