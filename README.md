# FARM — Frequency-Adaptive Recursive Mixture

**Time-series forecasting that splits a signal into frequency bands and lets each band decide how much
computation it needs.**

> 🚧 **Not released yet.** This repository is being prepared. The full method, code and results will be
> published together with the paper (planned for January 2027).

<!-- RELEASE: add a figure of the architecture here (assets/architecture.png) -->

## What FARM does

- **Frequency bands.** The input window is split into frequency bands that add up exactly to the original signal.
- **Recursive learners.** Each band is forecast by its own small network that can apply the same block several times.
- **Adaptive depth.** For every window and band, FARM decides how deep to compute, so simple windows stay cheap.
- **Explainable output.** Besides the forecast and its uncertainty, FARM reports which bands drive the forecast and
  how hard each window was — signals that can be used for early warning.

<!-- RELEASE: results table (FARM vs DLinear, PatchTST, iTransformer, TimeMixer on 9 public datasets) -->

## Install

```bash
pip install farm-forecast            # after the release
# or from source
pip install -e .
```

## Quick start

```python
from farm import farm_forecast

result = farm_forecast(values, horizon=30)     # values: history of one sensor, oldest first
result["forecast"], result["lower_95"], result["upper_95"]
result["diagnostics"]                          # weight and depth per frequency band
```

More in the documentation: [tutorials](docs/tutorials/), [theory](docs/theory/), [benchmarks](docs/benchmarks.md).

## Reproducing the benchmarks

```bash
pip install -e ".[benchmarks]"
python benchmarks/benchmark_public.py --datasets ETTh1 --models naive,dlinear,farm --seeds 0
```

## History

FARM has been developed since September 2025, first as private drafts during doctoral studies at Polzunov
Altai State Technical University, then in a research repository. See [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use FARM, please cite the paper (details at release) — see [CITATION.cff](CITATION.cff).

## Author

Hassan Al Ouatiq, Polzunov Altai State Technical University. Scientific supervisor: Prof. S. P. Pronin.

## License

To be chosen at release.
