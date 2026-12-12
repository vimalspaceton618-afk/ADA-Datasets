"""Build and preflight paired internal releases for ADA's curated trainer."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path

from .release import _atomic_file, _json, _lock, load_recipe, run_release, verify_release
from .training import (
    TrainingRelease, checked_parquet, document_schema, is_sha256, parquet_modules,
)


ARMS = ("control", "treatment")
LANGUAGES = ("en", "ta", "hi")


def equal_caps(totals: dict[str, int]) -> dict[str, int]:
    """Use the smallest verified train pool, ignoring validation and test."""
    if set(totals) != set(LANGUAGES) or any(type(n) is not int or n <= 0 for n in totals.values()):
        raise ValueError("control requires positive train targets for exactly en, ta and hi")
    return dict.fromkeys(LANGUAGES, min(totals.values()))


def _train_totals(manifest: dict) -> dict[str, int]:
    counts = manifest["composition"]["splits"]["train"]["language"]
    return {language: row["active_targets"] for language, row in counts.items()}


def _languages(release: TrainingRelease):
    """Stream one epoch of labels in verified packing order, without reading text."""
    arrow, _ = parquet_modules()
    manifest = release.manifest
    for name in manifest["splits"]["train"]["documents"]:
        with checked_parquet(release.directory, name, manifest["artifacts"][name],
                             document_schema(arrow)) as shard:
            for batch in shard.iter_batches(columns=["language_declared"], batch_size=256,
                                            use_threads=False):
                yield from batch.column(0).to_pylist()


def project_exposure(release: TrainingRelease, steps: int, batch_size: int, quota: int) -> dict:
    """Replay the ADA trainer's flattened first-K mask on a verified release."""
    blocks = release.manifest["splits"]["train"]["block_count"]
    bos = release.special_tokens["<|bos|>"]
    cursor = release.cursor("train")
    selected, skipped = Counter(), Counter()
    offset = 0
    # A row's first token is context shared with the preceding row. Only
    # the first block of each epoch introduces a new document at position 0.
    with ExitStack() as resources:
        for _ in range(steps):
            rows, cursor = release.next_batch("train", cursor, batch_size, repeat=True)
            remaining = quota
            for row in rows:
                if offset % blocks == 0:
                    resources.close()
                    labels = resources.enter_context(closing(_languages(release)))
                    language = next(labels)
                offset += 1
                for token, active in zip(row["input_ids"][1:], row["loss_mask"], strict=True):
                    if token == bos:
                        language = next(labels)
                    if active:
                        if remaining:
                            selected[language] += 1
                            remaining -= 1
                        else:
                            skipped[language] += 1
            if remaining:
                raise ValueError("ADA step cannot meet the planned target quota")
    release.check_active()
    return {
        "available_targets": _train_totals(release.manifest),
        "scheduled_targets": dict(selected),
        "skipped_by_quota": dict(skipped),
        "repeated_blocks": max(0, offset - blocks),
    }


def _split_digests(manifest: dict, split: str, kind: str) -> list[str]:
    return [manifest["artifacts"][path] for path in manifest["splits"][split][kind]]


def _train_mixture_recipe(manifest: dict) -> dict:
    return {key: value for key, value in manifest["recipe"].items() if key != "token_budgets"}


def _matching_targets(releases, batch_size: int, steps: int) -> int:
    quota = batch_size * releases[0].sequence_length
    for release in releases:
        cursor = release.cursor("train")
        for _ in range(steps):
            try:
                rows, cursor = release.next_batch("train", cursor, batch_size, repeat=True)
            except StopIteration as exc:
                raise ValueError("each ablation arm must have training blocks") from exc
            quota = min(quota, sum(sum(row["loss_mask"]) for row in rows))
    return quota


def plan_experiment(
    paths: dict[str, Path],
    pins: dict[str, str],
    status: Path,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    device: str,
    model_profile: str,
) -> dict:
    """Verify both arms and compute an identical active-target quota per step."""
    if (steps < 1 or batch_size < 1 or set(paths) != set(ARMS) or set(pins) != set(ARMS) or
            not all(is_sha256(pin) for pin in pins.values()) or pins["control"] == pins["treatment"]):
        raise ValueError("provide two distinct pinned releases and a positive training budget")
    with ExitStack() as stack:
        releases = []
        for arm in ARMS:
            release = stack.enter_context(TrainingRelease(paths[arm], pins[arm], status_path=status))
            verify_release(paths[arm], pins[arm])
            releases.append(release)
        control, treatment = releases
        left, right = control.manifest, treatment.manifest
        if (control.tokenizer_sha256 != treatment.tokenizer_sha256 or
                control.sequence_length != treatment.sequence_length or
                left["effective_denylist_sha256"] != right["effective_denylist_sha256"] or
                _train_mixture_recipe(left) != _train_mixture_recipe(right)):
            raise ValueError("release recipes must match apart from train token budgets")
        if _split_digests(left, "train", "blocks") == _split_digests(right, "train", "blocks"):
            raise ValueError("the ablation arms contain identical training blocks")
        for split in ("validation", "test"):
            if (not left["splits"][split]["block_count"] or
                    any(_split_digests(left, split, kind) != _split_digests(right, split, kind)
                        for kind in ("documents", "blocks"))):
                raise ValueError(f"both arms require the same non-empty ordered {split} artifacts")
        quota = _matching_targets(releases, batch_size, steps)
        if quota < 1:
            raise ValueError("ADA requires a positive active-target quota")
        exposure = {arm: project_exposure(release, steps, batch_size, quota)
                    for arm, release in zip(ARMS, releases)}
        return {
            "schema_version": 1,
            "projected_exposure": exposure,
            "release_manifest_sha256": dict(pins),
            "tokenizer_sha256": control.tokenizer_sha256,
            "sequence_length": control.sequence_length,
            "batch_size": batch_size,
            "steps": steps,
            "seed": seed,
            "device": device,
            "model_profile": model_profile,
            "targets_per_step": quota,
            "training_active_targets_per_arm": quota * steps,
            "test_active_targets_per_arm": left["splits"]["test"]["active_targets"],
        }


def build_pair(recipe_path: Path, output: Path, status: Path, *, steps: int, batch_size: int,
               workers: int = 1, seed: int = 2026, model_profile: str = "pilot",
               device: str = "cuda") -> dict:
    """Build a natural control and a capped treatment from one pinned intake."""
    recipe = load_recipe(recipe_path)
    if recipe["release_use"] != "internal" or recipe["token_budgets"]:
        raise ValueError("use an internal recipe with empty token_budgets")
    if not status.is_file() or steps < 1 or batch_size < 1 or not 1 <= workers <= 64:
        raise ValueError("require an initialized registry, positive schedule and 1..64 workers")
    output.mkdir(parents=True, mode=0o700, exist_ok=True)
    paths = {arm: output / arm for arm in ARMS}
    pins = {}
    with _lock(output / "pair.lock"):
        report = output / "pair.json"
        if report.exists():
            raise FileExistsError("pair.json already exists; choose a new output directory")
        for arm in ARMS:
            # load_recipe resolves pins relative to the original recipe. Both
            # arms use the same snapshot even if the caller edits that file.
            path = output / f"{arm}.recipe.json"
            payload = _json(recipe)
            if path.exists() and path.read_bytes() != payload:
                raise ValueError("output already belongs to another recipe")
            _atomic_file(path, payload)
            result = run_release(path, output / f"work-{arm}", paths[arm],
                                 workers=workers, status=status)
            pins[arm] = result["manifest_sha256"]
            if arm == "control":
                with TrainingRelease(paths[arm], pins[arm], status_path=status) as control:
                    recipe["token_budgets"] = equal_caps(_train_totals(control.manifest))

        plan = plan_experiment(paths, pins, status, steps=steps, batch_size=batch_size,
                               seed=seed, model_profile=model_profile, device=device)
        exposure = plan["projected_exposure"]
        caps = recipe["token_budgets"]
        available = exposure["treatment"]["available_targets"]
        missing = {arm: [lang for lang in LANGUAGES
                         if not exposure[arm]["scheduled_targets"].get(lang)] for arm in ARMS}
        result = {
            "schema_version": 1,
            "plan": plan,
            "treatment_caps": caps,
            "unused_caps": {lang: cap - available.get(lang, 0) for lang, cap in caps.items()},
            "missing_scheduled_languages": missing,
            "coverage_complete": not any(missing.values()),
        }
        _atomic_file(report, _json(result))
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--status-registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--model-profile", choices=("smoke", "pilot"), default="pilot")
    args = parser.parse_args()
    try:
        result = build_pair(args.recipe, args.output_dir, args.status_registry,
                            steps=args.steps, batch_size=args.batch_size, workers=args.workers,
                            seed=args.seed, device=args.device, model_profile=args.model_profile)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"ADA pilot: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["coverage_complete"]:
        parser.exit(2, "ADA pilot: incomplete language coverage; inspect pair.json before training\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
