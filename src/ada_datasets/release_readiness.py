"""Training-evaluation preflight for an already verified packed release."""

from collections.abc import Mapping

from .release_pack import SPLITS


def require_evaluation_splits(splits: Mapping) -> None:
    missing = [
        split for split in SPLITS
        if splits[split]["document_count"] < 1 or splits[split]["active_targets"] < 1
    ]
    if missing:
        raise ValueError(
            "release is not evaluation-ready; no documents or active targets in: "
            + ", ".join(missing)
        )
