# ADA v0.5 milestone · paired release builder

**Research question.** With the same approved source pool and active prediction
budget, does capping English, Tamil and Hindi at the smallest training pool
reduce ADA's validation loss relative to the natural mixture?

This experiment targets the [ADA curated pretrainer](https://github.com/vimalspaceton618-afk/ADA/blob/621b83a30880acff0f90986868bef14635aafc04/scripts/ada_pretrain_fineweb_edu.py).
It uses ADA's byte-level BPE, Parquet cursor, loss masks and private release registry.
The builder runs on CPU. The device and model profile describe a future run.
It never invokes training or downloads a corpus.

## Run the offline example

From this checkout on Linux, use a new private directory and the release extra.

```sh
set -eu
python -m pip install -e '.[release]'
root="$(mktemp -d)"
python examples/make_release_fixture.py --pilot --output-dir "$root/intake"
ada-curate governance --status "$root/status.json" init
python -m ada_datasets.pilot --recipe "$root/intake/recipe.json" \
  --status-registry "$root/status.json" --output-dir "$root/pair" \
  --steps 64 --batch-size 2 --model-profile smoke --device cpu
echo "$root/pair/pair.json"
```

For a real pilot use the existing private registry and an approved, pinned
internal recipe with empty `token_budgets`. Keep that registry across retries
and revocations. Never initialize a new registry to bypass quarantine.
Follow the [intake review](WIKIPEDIA_PILOT.md) first. The candidate snapshot
still requires a rights decision. Independent labels and a private GPU are
also outstanding.

## Read the result

The command creates `control/` and `treatment/` under the output directory.
Both are ADA releases. Treat the recipes, work directories and outputs as
private. Recipes include local paths. The aggregate `pair.json` contains
the plan and hashes without document text or paths.

1. Verify the natural control and use the smallest of its three language
   training totals as the cap for each language. Targets include EOS.
   Whole documents that do not fit are skipped. Inspect `unused_caps`.
2. Rebuild with only those caps changed. Require matching tokenizers, sequence
   lengths, denylist state, and ordered validation and test artifacts.
   Identical train blocks invalidate the comparison.
3. Choose the smallest active-target count across both arms' planned batches.
   Replay both cursors from step zero. ADA takes the first K active targets in
   each flattened batch. BOS and padding have no loss. One context token
   overlaps adjacent blocks. Labels follow document order across boundaries.
4. Inspect `plan.projected_exposure` per arm. `available_targets` counts a
   single pass. `scheduled_targets` counts loss targets including repeats.
   `skipped_by_quota` counts active positions excluded by K.
   `repeated_blocks` counts block reads after the first pass.
   Compare each scheduled count divided by `training_active_targets_per_arm`.
   Equal caps can still give unequal shares. Declared languages can be wrong.

Exit 2 with a report means a scheduled language is absent in at least one
arm. Review pool size, document lengths and the schedule before training.
The builder does not revoke the component releases. Exit 1 signals a build
or verification error. An interrupted build can reuse the same directory and
recipe until a report is published. Use a fresh directory after completion.
Exit 0 indicates language coverage alone. Review the size of the mixture
difference and repetition before committing compute. The existing standalone
ablation runner remains usable for other experiments with fewer languages.

## Plan and acceptance criteria

- **Software milestone.** Reproduce the command above, verify both manifest
  hashes independently, and check the masked counts sum to the planned
  per-arm budget. The projection assumes the current ADA sequential reader
  with full steps. Revalidate it if sampling or masking changes.
- **Private experiment.** Freeze recipe, tokenizer, trainer revision, rejection
  evaluation and schedule. Use the [paired runner](../examples/run_ada_ablation.py)
  with the two directories and independently recorded pins. Follow the
  [three-seed protocol](WIKIPEDIA_PILOT.md) for the pilot profile. Record
  validation loss differences (treatment minus control), every seed, mean,
  uncertainty, throughput and repeated exposure. Reserve test results for
  the frozen comparison. An aggregate win cannot establish a win in each
  language. Add per-language held-out metrics before adopting a mixture.
- **Scale decision.** Check source approval, independent language and quality
  measurements, multi-host recovery, and cost per active target. If the
  paired results are inconclusive, retain the control and expand the study.
  The fixture supplies no model-quality evidence.

## Why start with this comparison?

[DataComp-LM](https://arxiv.org/abs/2406.11794) motivates holding the training
recipe and evaluation fixed while varying curation. [DoReMi](https://arxiv.org/abs/2305.10429)
demonstrates that domain weights learned with a proxy model can matter.
Neither establishes optimal language weights for ADA. This pilot uses one
interpretable intervention before considering learned weights. Capping also
changes which documents survive and how often they repeat. The measured
effect therefore belongs to the full selection policy.
