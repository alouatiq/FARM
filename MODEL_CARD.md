# Model card: FARM

| | |
|---|---|
| Model | FARM — Frequency-Adaptive Recursive Mixture (time-series forecasting) |
| Version | 0.3.0 |
| Licence | free for non-commercial use; commercial use needs written permission (see LICENSE) |
| Author | Hassan Al Ouatiq, Polzunov Altai State Technical University |
| Input / output | a window of past values of one or several series → a multi-step forecast, a 95 % band and diagnostics |

## Intended use
Forecasting of sensor and process signals that mix slow drifts with periodic or cyclic components (pressure,
vacuum, temperature, load, energy, weather), and early warning based on the forecast's uncertainty and on the
model's diagnostic signals.

## Not intended for
Prices of financial assets and other series close to a random walk (no model predicts them reliably), or
safety-critical decisions without an independent alarm (for example a tolerance check).

## Evaluation
Nine public datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic, Exchange, ILI), four horizons
each, five seeds, against PatchTST, iTransformer, TimeMixer, DLinear and DLinear with per-window normalisation.
Mean rank of six models: 1.72 by MAE and 2.19 by MSE (best in both). The MAE gain over PatchTST is significant
(Wilcoxon p = 0.004), the MSE gain is not (p = 0.53). On Exchange, a series close to a random walk, the last
observed value beats every model. Details: `benchmarks/results/summary.md`.

## Limitations
- Sudden faults that leave no trace in the recent history cannot be forecast; FARM complements a tolerance check.
- The optional parts (depth gate, band weighting, channel attention) change the error by less than one per cent on
  most datasets; validation decides whether to use them.
- Accuracy depends on how well the forecast uncertainty is calibrated on held-out data.

## Data
Trained and evaluated on public datasets only. No proprietary data are included in this repository.
