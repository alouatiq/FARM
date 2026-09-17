# Model card: FARM

| | |
|---|---|
| Model | FARM — Frequency-Adaptive Recursive Mixture (time-series forecasting) |
| Version | 0.2.0 (not released) |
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
<!-- RELEASE: summary of the benchmark (9 public datasets, 5 seeds, MSE/MAE, comparison and ablations) -->
Results on public benchmarks will be published with the paper.

## Limitations
- Sudden faults that leave no trace in the recent history cannot be forecast; FARM complements a tolerance check.
- Accuracy depends on how well the forecast uncertainty is calibrated on held-out data.

## Data
Trained and evaluated on public datasets only. No proprietary data are included in this repository.
