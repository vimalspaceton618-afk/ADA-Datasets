# Operate an ADA training release

ADA Curator publishes immutable document and token shards on private Linux storage. Use the same Python, ADA Curator, and dependency versions on the coordinator and workers. Mount the recipe and its assets at the same absolute paths on each host. Use a volume that supports advisory `flock`, atomic directory rename without replacement, and fsync. Verify these properties across hosts before placing a real corpus on the volume. Give curation workers access to raw intake and work files. Give the trainer read access to the curated release and permission to record checkpoints in the governance registry.

## Build and verify the fixture

Run from an ADA-Datasets checkout with the matching release environment. Use a fresh private directory for each distinct recipe and its output.

```sh
python -m pip install '.[release]'
umask 077
pilot_root=$(mktemp -d)
python examples/make_release_fixture.py --output-dir "$pilot_root/input"
ada-curate governance --status "$pilot_root/status.json" init
ada-curate release --recipe "$pilot_root/input/recipe.json" \
  --work-dir "$pilot_root/work" --output "$pilot_root/release" \
  --workers 2 --status "$pilot_root/status.json"
release_sha=$(sha256sum "$pilot_root/release/manifest.json" | cut -d ' ' -f 1)
ada-curate verify --output "$pilot_root/release" --expected-manifest-sha256 "$release_sha"
```

For operational runs, record the verified manifest digest in the private handoff alongside the dependency versions and status-registry location. The trainer uses that independently recorded digest. The fixture command computes it from the directory for convenience. Review the dataset card, split coverage, expected token-budget shortfalls, rejection counts, model pins, and artifact inventory before handing off a real release.

In the companion ADA environment, install the matching ADA-Datasets wheel with its `release` extra and install ADA with its pretraining dependencies. From the ADA checkout, use the same release directory and registry values.

```sh
python scripts/ada_pretrain_fineweb_edu.py --device cpu --model-profile smoke \
  --curated-release "$pilot_root/release" --curated-release-sha256 "$release_sha" \
  --release-status-registry "$pilot_root/status.json" --output-dir "$pilot_root/checkpoints" \
  --max-steps 2 --batch-size 1 --save-every 1 --eval-every 1 --eval-batches 1
```

## Run work across hosts

1. Prepare a schema v1 recipe using the fixture layout. Give each input JSONL file a unique SHA-256 pin. Pin the schema v2 source policy, tokenizer, optional holdouts and denylist, and approved local model files. Set a review date in `curation.as_of_date`. Include the approval and attribution metadata, terms evidence, retention decision, and opt-out contact in the private registry. Set `release_use` to the actual intended use.
2. Run `ada-curate release --recipe RECIPE --work-dir WORK --output RELEASE --prepare-only` on the coordinator. Use the reported task count to dispatch `ada-curate worker --work-dir WORK --task-id N` for each zero-based task ID on the shared volume.
3. Run the same `release` command with `--workers 0 --status STATUS` in place of `--prepare-only` when all tasks finish. Workers verify input pins. The coordinator verifies task receipts and final artifact hashes before publication, and registers the published manifest with the initialized status registry.

Monitor worker exit status and receipt completion, input and output bytes, elapsed time, free bytes and inodes on both the work and release volumes, and coordinator memory. Worker processing is distributed by input file. The coordinator performs corpus-wide deduplication and packing, so size its disk and time separately. Allow space for the retained worker outputs, the coordinator's SQLite build and checkpoint, and temporary packing output. Keep work directories, source policy, hashes, and model evidence private. Worker files hold candidate text. The checkpoint stores metadata, fingerprints, and offsets into those files.

## Retry an interrupted build

Retry an interrupted worker with its original task ID. Repeat the coordinator's `ada-curate release` command with the original recipe, work directory and destination. Reuse the original `--status` and `--parent` values if supplied. Use `--workers 0` if all intake tasks have already completed. The coordinator verifies their receipts and payloads before opening its checkpoint.

After corpus-wide deduplication and split assignment finish, the coordinator saves `index.sqlite` and `receipt.json` under `WORK/corpus-checkpoints/v1-<sha256>/`. The receipt binds the completed index to the run and the ordered worker receipts. The coordinator opens a verified checkpoint read-only on retry. It rebuilds an incomplete or invalid index from verified worker outputs and can replace a damaged checkpoint. Preserve private evidence before retrying if you are investigating an incident. An interruption during packing restarts packing from the beginning. If publication already completed, retry verifies the existing release and reconciles registry registration when requested.

The `release` response reports `corpus_checkpoint` as `built` when creating the index, `reused` when opening it, or `skipped` when verifying an existing published release. Use a fresh work directory if worker receipts or payloads fail verification, the input or recipe changes, or the work directory was created by an earlier Curator version. If the coordinator reaches a cross-shard candidate limit, review corpus skew and duplicated boilerplate before building a new recipe.

With the release extra installed, run `python -m unittest discover -s tests -p test_release_checkpoint.py -v` to exercise these recovery cases on synthetic data.

## Verify input decisions

New schema v2 manifests set `input_decision_coverage` to `1`. Verification reconciles the pinned input shards and their line counts with three outcomes.

- An accepted Parquet document records the input shard digest, one-based line number, and SHA-256 of the original line bytes.
- A rejected line appears in `audit.jsonl` with its shard ordinal, line number, line hash, and decision reason.
- A document excluded by the training token budget appears in `budget-audit.jsonl` with the same input position and line hash fields.

Artifact-only verification checks for missing, duplicate, and out-of-range positions across all three outcomes. To check the original intake, supply the private recipe and retain access to its input shards. The verifier streams each shard, validates the shard and per-line SHA-256 digests, and reports `verified_input_lines`. Line hashes include original line endings, including CRLF where present. Review the source policy and model evaluation evidence when assessing the decisions themselves.

```sh
ada-curate verify --output "$pilot_root/release" \
  --recipe "$pilot_root/input/recipe.json" --expected-manifest-sha256 "$release_sha"
```

For operational verification, use the manifest digest recorded during handoff. The manifest includes counts for all three outcomes. The verifier indexes document identities and line decisions in temporary SQLite storage. Use private temporary storage with enough disk space and protect shard and line hashes as intake evidence. Earlier v0.4 schema v2 releases continue to verify in artifact-only mode using their original rules.

## Quarantine and replace a release

The status registry records release lineage, checkpoint digests, downstream copies, and deletion-receipt digests. Store it on the private shared volume, and save each reviewed registry head in a separate access-controlled audit system. Use `ada-curate governance --status STATUS verify --expected-head-sha256 HEAD` to match a known head. Hash chaining detects edits to existing records. An independently retained head detects replacement with a different history.

For each stored copy, create a private inventory record with a unique copy reference, location, and responsible operator. Register its digest using `ada-curate governance --status STATUS register-copy --copy-sha256 COPY --artifact-kind release --artifact-sha256 RELEASE_SHA` or `--artifact-kind checkpoint`. Include storage replicas, caches, and backups in this inventory.

ADA registers the SHA-256 of each immutable `checkpoint.json` index, which binds the checkpoint files. Resume repairs an interrupted registration for an active release. During quarantine inventory, reconcile any previously published checkpoint indexes that missed registration with `ada-curate governance --status STATUS register-checkpoint --checkpoint-sha256 CHECKPOINT_SHA --release-sha256 RELEASE_SHA`.

On receipt of a valid withdrawal, store the protected request and identify every release root in scope. Run `ada-curate governance --status STATUS quarantine --release-sha256 RELEASE_SHA --tombstone-sha256 REQUEST_SHA` to block registered releases and descendants. The command reports affected release, checkpoint, and copy digests. Stop the affected jobs and revoke access to the quarantined files in storage, including files held by readers that started before quarantine.

Add the withdrawal to the cumulative denylist and pin the new file in a successor recipe. Run `ada-curate release --recipe SUCCESSOR_RECIPE --work-dir SUCCESSOR_WORK --output SUCCESSOR --parent RELEASE --status STATUS`. The coordinator validates the parent, expands exact document aliases, and publishes a newly verified replacement. Use its `revocation-impact.json` to locate affected parent document and token shards. Hand off the replacement manifest digest for new training.

After a responsible operator verifies removal or records approved retention restrictions for an affected copy, preserve the evidence privately. For completed deletion, record the receipt with `ada-curate governance --status STATUS receipt --artifact-kind copy --artifact-sha256 COPY --receipt-sha256 RECEIPT`. Use the corresponding `release` or `checkpoint` kind for primary artifacts. `governance verify` reports pending deletions. Review checkpoint disposal with the model owner because physical deletion and model unlearning are distinct operations.

## Opt-in repetition and evaluation gates

Set the recipe's top-level `"quality_profile": "multilingual-heuristic-v1"`
to reject extreme repeated words or repeated four-word phrases before the
quality score is applied. It uses the existing normalized Unicode word
stream for English, Tamil, and Hindi and does not apply to documents under
32 words. Rejections are audited as `excessive_repetition`, without text.
The profile is pinned by the recipe; use a fresh work directory when
enabling it. Omitting it preserves the existing curation decisions.
The heuristic does not verify factual claims, and it can reject deliberately
repetitive documents. Validate against real, independently labeled samples.

Before handing off a release for a training comparison, run:

```sh
ada-curate verify --output RELEASE --recipe RECIPE --require-evaluation-splits
```

The extra check requires at least one document and an active prediction
target in each of train, validation, and test. Ordinary integrity verification
remains available for small or intentionally split-limited releases.
A nonempty split is necessary for evaluation, not proof of adequate size,
independence, or quality.
