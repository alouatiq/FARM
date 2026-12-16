# Contributing

Thank you for your interest in FARM.

- **Questions and bugs:** open an issue with a minimal example (data shape, horizon, the error or the result you
  expected).
- **Pull requests:** one change per pull request, with a test in `tests/`. Run `python -m pytest` before opening it.
- **Benchmarks:** new datasets or baselines go in `benchmarks/`, using public data only and the same protocol
  (splits, scaling, metrics) as the existing ones.
- **Style:** code formatted to 120 columns; docstrings explain what a function does and why, in plain words.

- **Licence:** FARM is free for non-commercial use but not open source (see LICENSE). By opening a pull request you agree that the author may
  use your contribution under the same terms.
- **Releases:** made by the maintainer only, following [RELEASING.md](RELEASING.md).
