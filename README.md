# ADA-Datasets

**A provenance-first, reproducible training-data preparation toolkit for language-model research.**

[![ADA Curator checks](https://github.com/vimalspaceton618-afk/ADA-Datasets/actions/workflows/tests.yml/badge.svg)](https://github.com/vimalspaceton618-afk/ADA-Datasets/actions/workflows/tests.yml)

ADA Curator is an open-source Python toolkit for researchers and engineers who need to curate approved multilingual text into auditable, reproducible training releases. It was built for the ADA research program, but its JSONL intake, filtering, split assignment, audit and verification tools can be used independently of ADA.

**Current version:** 0.6.0 · Python 3.10+ · Apache-2.0

## Try it locally

The basic example runs on CPU. It needs no GPU, model downloads, API key or network calls after installation. Start from a fresh checkout on Linux or another compatible Python environment.

```sh
git clone https://github.com/vimalspaceton618-afk/ADA-Datasets.git
cd ADA-Datasets
python -m pip install -e .
ada-curate run --input examples/input.jsonl \
  --sources examples/sources.json --output .runs/demo-v1
ada-curate verify --output .runs/demo-v1
```

The synthetic demonstration produces training, validation and test JSONL files, a content-free decision audit, and a manifest. Use a new output directory for subsequent builds: existing snapshots are never overwritten.

## What the toolkit does

- **Source governance:** rejects unapproved inputs and opt-outs; records operator-reviewed rights declarations.
- **Quality and deduplication:** normalizes text, applies heuristic filters, exact and fuzzy deduplication, and benchmark contamination checks.
- **Reproducible experiments:** deterministic family-aware train/validation/test splits, pinned configuration, ordered input and output digests, and audit records.
- **Training artifacts:** optionally creates typed Parquet documents and packed token blocks with a pinned tokenizer and a dataset card.
- **Operational recovery:** verified worker receipts and a private corpus index checkpoint support restarting an interrupted release on suitable Linux storage.
- **Evaluation:** accepts independently reviewed labels to measure filtering and language-ID performance; supports a successor-snapshot revocation workflow.

The released configuration supports English, Tamil and Hindi. The base pipeline uses declared languages; pinned local models can optionally provide language-ID evidence. A language declaration is not a guarantee of correctness.

## Create and verify a training release (Linux)

This fixture is synthetic and exercises all three splits.

```sh
python -m pip install -e '.[release]'
python examples/make_release_fixture.py --output-dir .runs/fixture
ada-curate governance --status .runs/status.json init
ada-curate release --recipe .runs/fixture/recipe.json \
  --work-dir .runs/work --output .runs/release --workers 2 \
  --status .runs/status.json
ada-curate verify --output .runs/release --recipe .runs/fixture/recipe.json
```

The release verifier checks artifacts and decisions; the recipe-based check compares decisions with the original input bytes. The trainer handoff requires the independently recorded manifest digest and the private governance registry. For distributed execution, prepare the job with `release --prepare-only`, run one worker task per shard, then finalize with `release --workers 0`. Read the [release operations guide](docs/RELEASE_OPERATIONS.md) before using real data or remote workers.

## Evidence and current limits

The repository includes automated unit tests, offline CLI smoke checks, a Python 3.10–3.13 CI matrix and installed release-wheel tests. [View CI results](https://github.com/vimalspaceton618-afk/ADA-Datasets/actions/workflows/tests.yml). To run the baseline suite locally:

```sh
python -m unittest discover -s tests -v
```

See [release validation history](docs/V0.4_REPORT.md) and the [independent evaluation methodology](docs/LANGUAGE_AND_DATA_EVALUATION.md). Synthetic fixtures and software checks demonstrate pipeline behavior, not production-scale data quality or downstream model gains.

This is a research-stage reference implementation. Heuristic quality rules and PII checks are fallible; declared source rights must be independently reviewed; real multilingual quality, physical hardware-scale performance, and downstream pretraining benefit are not established. No raw corpus is uploaded to GitHub. Revocation creates a successor snapshot, not retroactive removal from every copy or model weight.

## Next research milestones

- Validate quality filtering on independent, rights-cleared multilingual labels, including valid short text, repetition and false-but-fluent examples.
- Compare baseline and curated data in a small, matched-budget ADA training experiment using a held-out test set.
- Test interruption recovery and reproducibility at larger corpus sizes, then measure throughput and resource usage.
- Invite independent users to reproduce the demo or report specific compatibility issues, without sharing private corpora.

## Documentation

- [Input contracts and versioned reference workflows](docs/REFERENCE_WORKFLOWS.md)
- [Release operations and trainer handoff](docs/RELEASE_OPERATIONS.md)
- [Controlled ADA pilot](docs/ADA_PILOT.md)
- [Research, source rights and limitations](docs/RESEARCH_AND_POLICY.md)
- [Language and filter evaluation](docs/LANGUAGE_AND_DATA_EVALUATION.md)
- [Synthetic notebook](notebooks/notebook_v0.4.ipynb)

## Contributing

Bug reports, reproducible tests, improvements to documentation and transparent CPU benchmarks are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md). Start with a minimal synthetic fixture and the exact version, expected behavior and actual result; do not attach private training records.

## License

Apache License 2.0. See [LICENSE](LICENSE). Third-party data and optional model weights have separate terms and require independent review. Public code is not confidential or a claim of patented technology.
