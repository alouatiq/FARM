# FARM — Frequency-Adaptive Recursive Mixture

**Time-series forecasting that splits a signal into frequency bands and lets each band decide how much
computation it needs.**

## What FARM does

- **Frequency bands.** The input window is split into frequency bands that add up exactly to the original signal.
- **Recursive learners.** Each band is forecast by its own small network that can apply the same block several times.
- **Adaptive depth.** For every window and band, FARM decides how deep to compute, so simple windows stay cheap.
- **Explainable output.** Besides the forecast and its uncertainty, FARM reports which bands drive the forecast and
  how hard each window was — signals that can be used for early warning.
