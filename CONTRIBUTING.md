# Contributing to ADA-Datasets

Thank you for helping improve this research toolkit. The most useful contributions make data decisions reproducible, easier to understand, or better tested.

## Start with a reproducible issue

- Check existing [issues](https://github.com/vimalspaceton618-afk/ADA-Datasets/issues) and pull requests for duplicates.
- Include the version or commit, Python version, operating system, exact command, expected behavior and observed result.
- Use synthetic or explicitly authorized example text. Never publish private corpora, source approval records, credentials, personal information, model weights or private audit registries.
- For a feature proposal, explain the user problem and scope before changing the data contract. For a performance improvement, include the baseline and comparison on the same workload.

## Set up locally

From the repository root:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m compileall -q src
```

Use `python -m pip install -e '.[release]'` when testing optional Parquet/tokenizer release functionality. Follow the [README](README.md) for the no-GPU CLI smoke demo. Optional model weights require separate operator-reviewed rights and checksums; the baseline suite does not need them.

## Pull requests

Keep changes focused. Add a regression test for behavior changes and update relevant docs. Describe how you tested and what you could not verify. Never report a GPU result, real-text quality, downstream model benefit or ecosystem adoption unless independently supported. Maintainers review changes before merging; acknowledge AI assistance where appropriate and take responsibility for the contribution.

Contributions to this public repository are covered by the [Apache-2.0 license](LICENSE). See [research and policy](docs/RESEARCH_AND_POLICY.md) for source-rights boundaries.
