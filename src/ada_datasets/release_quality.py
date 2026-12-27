"""Deterministic intake heuristics; neither a language nor a factuality model."""

from collections import Counter
from collections.abc import Sequence

MULTILINGUAL_HEURISTIC_V1 = "multilingual-heuristic-v1"


def repetition_reason(words: Sequence[str]) -> str | None:
    """Flag extreme repetition in normalized Unicode words, not short text."""
    size = len(words)
    if size < 32:
        return None
    if Counter(words).most_common(1)[0][1] * 100 >= size * 65:
        return "excessive_repetition"
    width = 4
    count = size - width + 1
    unique = {tuple(words[i:i + width]) for i in range(count)}
    if (count - len(unique)) * 100 >= count * 80:
        return "excessive_repetition"
    return None
