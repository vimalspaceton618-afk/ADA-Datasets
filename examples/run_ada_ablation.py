"""Run a matched-budget ADA mixture experiment on two approved releases."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from ada_datasets.core import file_digest
from ada_datasets.pilot import ARMS, plan_experiment
from ada_datasets.training import is_sha256


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        obj = json.load(stream)
    if not isinstance(obj, dict):
        raise ValueError("experiment metadata must be an object")
    return obj


def _write_json(path: Path, result: dict) -> None:
    # Publish once so interrupted reports do not masquerade as completed runs.
    staged = path.with_suffix(".pending")
    with staged.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    staged.replace(path)


def _valid_loss(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def run_experiment(
    trainer: Path,
    output: Path,
    paths: dict[str, Path],
    status: Path,
    plan: dict,
) -> dict:
    """Train both arms, then evaluate their completed checkpoints on test."""
    trainer = trainer.resolve(strict=True)
    if not trainer.is_file():
        raise ValueError("trainer must be a Python file")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = {**plan, "trainer_script_sha256": file_digest(trainer)}
    _write_json(output / "ablation_plan.json", plan)
    commands, summaries = {}, {}
    pins = plan["release_manifest_sha256"]
    target_budget = plan["training_active_targets_per_arm"]
    for arm in ARMS:
        command = [
            sys.executable, str(trainer), "--output-dir", str(output / arm),
            "--curated-release", str(paths[arm]), "--curated-release-sha256", pins[arm],
            "--release-status-registry", str(status), "--max-steps", str(plan["steps"]),
            "--batch-size", str(plan["batch_size"]), "--seed", str(plan["seed"]),
            "--device", plan["device"], "--model-profile", plan["model_profile"],
            "--targets-per-step", str(plan["targets_per_step"]),
            "--max-train-tokens", str(target_budget),
        ]
        subprocess.run(command, check=True)
        summary = _json(output / arm / "run_summary.json")
        if (summary.get("status") != "COMPLETED" or summary.get("dataset_revision") != pins[arm] or
                summary.get("target_steps") != plan["steps"] or summary.get("tokens_seen_total") != target_budget or
                not _valid_loss(summary.get("latest_validation_loss"))):
            raise ValueError(f"{arm} training output does not match the ablation plan")
        commands[arm] = command
        summaries[arm] = {"validation_loss": summary["latest_validation_loss"]}

    for arm in ARMS:
        subprocess.run([*commands[arm], "--evaluate-test", "--resume"], check=True)
        test = _json(output / arm / "test_evaluation.json")
        if (test.get("release_manifest_sha256") != pins[arm] or
                test.get("active_targets") != plan["test_active_targets_per_arm"] or
                not is_sha256(test.get("checkpoint_manifest_sha256")) or not _valid_loss(test.get("test_loss"))):
            raise ValueError(f"{arm} test metrics do not match the verified experiment")
        summaries[arm].update(test_loss=test["test_loss"], checkpoint_manifest_sha256=test["checkpoint_manifest_sha256"])
    result = {
        "plan": plan,
        "results": summaries,
        "treatment_minus_control_test_loss": summaries["treatment"]["test_loss"] - summaries["control"]["test_loss"],
    }
    _write_json(output / "ablation_report.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", type=Path, required=True)
        parser.add_argument(f"--{arm}-sha256", required=True)
    parser.add_argument("--status-registry", type=Path, required=True)
    parser.add_argument("--trainer", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model-profile", choices=("pilot", "smoke"), default="pilot")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and (args.trainer is None or args.output_dir is None):
        parser.error("--trainer and --output-dir are required for an executed experiment")
    paths = {arm: getattr(args, arm) for arm in ARMS}
    pins = {arm: getattr(args, f"{arm}_sha256") for arm in ARMS}
    try:
        result = plan_experiment(paths, pins, args.status_registry, steps=args.steps,
                                 batch_size=args.batch_size, seed=args.seed, device=args.device,
                                 model_profile=args.model_profile)
        if not args.dry_run:
            result = run_experiment(args.trainer, args.output_dir, paths, args.status_registry, result)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"ablation: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
