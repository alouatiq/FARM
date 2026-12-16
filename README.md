<div align="center">

# FARM

### Frequency-Adaptive Recursive Mixture for multi-scale time-series forecasting

[![tests](https://github.com/alouatiq/FARM/actions/workflows/tests.yml/badge.svg)](https://github.com/alouatiq/FARM/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f6f8b)
![pytorch](https://img.shields.io/badge/PyTorch-%E2%89%A5%202.0-1f6f8b)
![paper](https://img.shields.io/badge/paper-under%20review-9aa5b1)
[![license](https://img.shields.io/badge/license-non--commercial-22303c)](https://github.com/alouatiq/FARM/blob/main/LICENSE)

</div>

FARM forecasts sensor and process signals that carry several time scales at once, for example a slow
drift, a daily cycle and fast fluctuations. It cuts the input window into frequency bands, gives every
band its own small recurrent-depth network, and adds the band forecasts to a linear path. Besides the
forecast it returns a 95 % interval and, for each band, its weight and how deep the network went.

<p align="center"><img src="https://raw.githubusercontent.com/alouatiq/FARM/main/assets/benchmark_rank.png" width="720" alt="Mean rank of FARM and five baselines"></p>

## Highlights

- **Best mean rank of six models** on nine public benchmarks (36 dataset/horizon pairs, five seeds):
  1.72 by MAE and 2.19 by MSE.
- **Honest baselines.** DLinear is also run with per-window normalisation; this simple model comes within
  about 2 % of FARM, and the comparison is reported, not hidden.
- **Lossless band split.** The bands are taken from the real FFT of the window and add up to it exactly.
- **Readable output.** Band weights and expected depth per window come with every forecast.
- **Small and fast to train.** Median run time is about half that of PatchTST on the same GPU.

## How it works

```mermaid
flowchart LR
    X["input window<br/>(channels × steps)"] --> N["normalise<br/>per window"]
    N --> F["FFT split into<br/>K frequency bands"]
    N --> S["linear path"]
    F --> B1["band 1 network<br/>one block, reused d times"]
    F --> B2["…"]
    F --> BK["band K network<br/>one block, reused d times"]
    B1 -- "weight w₁" --> SUM(("+"))
    B2 --> SUM
    BK -- "weight w_K" --> SUM
    S --> SUM
    SUM --> Y["forecast (H steps)<br/>+ 95 % interval<br/>+ band weights and depth"]
```

1. Each window is scaled by its own mean and standard deviation; the forecast is scaled back at the end.
2. The real FFT of the window is cut into K dyadic bands (low frequencies to high). Each band is turned
   back into a time signal, so the K signals sum to the window.
3. Every band has one residual block that is applied up to D times with the same weights. An optional
   gate mixes the outputs of the different depths for each window.
4. Each band forecast is scaled by a weight from 0 to 1 and added to a linear forecast of the whole window.
   An optional attention step lets the channels of one band exchange information.

<p align="center"><img src="https://raw.githubusercontent.com/alouatiq/FARM/main/assets/band_decomposition.png" width="640" alt="A synthetic window split into four bands"></p>

## Results on public data

Nine datasets that are standard in long-horizon forecasting: ETTh1, ETTh2, ETTm1, ETTm2, Weather,
Electricity, Traffic, Exchange and ILI. Lookback 336 steps (ILI 104), four horizons per dataset, five seeds,
the same splits and scaling for every model. FARM's setting for each dataset was chosen on validation data
only.

<p align="center"><img src="https://raw.githubusercontent.com/alouatiq/FARM/main/assets/benchmark_mae_map.png" width="680" alt="FARM MAE relative to each baseline"></p>

| Compared with | FARM lower MAE in | Median change of MAE | Wilcoxon p (MAE) |
|---|:---:|:---:|:---:|
| PatchTST | 29 of 36 | −1.6 % | 0.004 |
| DLinear + normalisation | 26 of 36 | −2.1 % | 0.006 |
| TimeMixer | 33 of 36 | −3.4 % | < 0.001 |
| iTransformer | 34 of 36 | −4.6 % | < 0.001 |
| DLinear | 32 of 36 | −6.7 % | < 0.001 |

What the numbers do **not** say: against PatchTST the MSE difference is not significant (p = 0.53), and on
Exchange (exchange rates, close to a random walk) the plain last value beats every model, FARM included.
Full tables with mean ± std: [benchmarks/results/summary.md](benchmarks/results/summary.md); every single
run: [benchmarks/results/results.csv](benchmarks/results/results.csv).

<p align="center"><img src="https://raw.githubusercontent.com/alouatiq/FARM/main/assets/benchmark_cost.png" width="620" alt="Accuracy against training time"></p>

## Install

```bash
pip install farm-forecast
```

Or a specific release, or the latest code:

```bash
pip install https://github.com/alouatiq/FARM/releases/download/v0.3.0/farm_forecast-0.3.0-py3-none-any.whl
pip install git+https://github.com/alouatiq/FARM.git
```

For development (tests, benchmark, figures):

```bash
git clone https://github.com/alouatiq/FARM.git && cd FARM
pip install -e ".[test,benchmarks]"
```

FARM needs Python 3.10 or newer, NumPy and PyTorch 2. On import it prints a one-line licence notice; set
`FARM_QUIET=1` to hide it.

## Quick start

```python
import numpy as np
from farm import farm_forecast

values = np.loadtxt("my_sensor.csv")          # one series, oldest value first
result = farm_forecast(values, horizon=30)

result["forecast"]                             # 30 future values
result["lower_95"], result["upper_95"]         # 95 % interval
result["diagnostics"]                          # weight and expected depth of each band
result["mode"]                                 # how the forecast was made (see below)
```

`farm_forecast` picks one of three modes. With a checkpoint (`checkpoint="model.pt"` or the
`FARM_CHECKPOINT` variable) it uses a trained model. Without one it trains a small FARM on the history it was
given, which needs at least about 40 training windows. For very short histories it falls back to the last
value plus the recent slope and says so.

### Training on your own data

```python
from farm import FARMTSConfig, FARMTS, make_windows, fit, predict, diagnostics, save_checkpoint

X, Y = make_windows(series, lookback=336, horizon=96)       # (N, 336), (N, 96)
a, b = int(0.7 * len(X)), int(0.8 * len(X))                 # time order: train / validation / test

model = FARMTS(FARMTSConfig(lookback=336, horizon=96, n_bands=4))
fit(model, X[:a], Y[:a], X[a:b], Y[a:b])                    # early stopping on the validation part
Y_hat = predict(model, X[b:])
diag = diagnostics(model, X[b:])                            # band weights and expected depth per window
save_checkpoint(model, X[a:b], Y[a:b], "model.pt")         # then farm_forecast(values, 96, checkpoint="model.pt")
```

The configuration switches the optional parts on and off (`use_gate`, `use_resonance`, `channel_mix`), so
each of them can be tested on your data. See [docs/](docs/) for the details.

## Reproduce the benchmark

```bash
pip install -e ".[benchmarks]"
python benchmarks/benchmark_public.py --datasets ETTh1 --horizons 96 --models naive,dlinear,farm --seeds 0
python benchmarks/summarize.py            # tables -> benchmarks/results/summary.md
python assets/make_figures.py             # figures of this page
```

Datasets are downloaded to `data/` on first use (`BENCH_DATA` and `BENCH_OUT` change the folders).
[benchmarks/README.md](benchmarks/README.md) lists the protocol and all scripts.

## Repository

```
src/farm/          model (FARMTS, band split, training) and the one-call forecaster
tests/             unit tests, run on Python 3.10 to 3.12 on every push
benchmarks/        benchmark scripts, the selection on validation data, all results
assets/            figures of this page and the script that makes them
docs/              documentation (method, tutorials, API)
examples/          pointers to the runnable tutorial code
.github/workflows/ automatic checks: tests on every push, documentation build, upload to PyPI on every release
```

Every folder has its own README that explains its files. How versions are released: [RELEASING.md](RELEASING.md).

## Citation

A paper describing FARM is under review. Until it is published, please cite the software
([CITATION.cff](https://github.com/alouatiq/FARM/blob/main/CITATION.cff)):

```bibtex
@software{al_ouatiq_farm_2026,
  author  = {Al Ouatiq, Hassan},
  title   = {{FARM}: Frequency-Adaptive Recursive Mixture for multi-scale time-series forecasting},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/alouatiq/FARM}
}
```

## Licence

FARM is **free for non-commercial use**: research, teaching, study and evaluation, including publishing the
results you obtain with it. **Commercial use needs written permission** (alh@dr.com). It is not open-source
software: copyright © 2025-2026 Hassan Al Ouatiq, all rights reserved apart from these terms. Full text:
[LICENSE](https://github.com/alouatiq/FARM/blob/main/LICENSE); in Python: `farm.license()`.

## Author

Hassan Al Ouatiq, Polzunov Altai State Technical University (Barnaul, Russia), alh@dr.com.
Scientific supervisor: Prof. S. P. Pronin.
