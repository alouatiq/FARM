# tests

Unit tests, run with `python -m pytest` from the repository root (GitHub Actions runs them on Python 3.10, 3.11
and 3.12 on every push).

| File | What is checked |
|---|---|
| `test_model.py` | the band edges cover the spectrum; the bands sum to the window and are orthogonal; output shapes; the forecast follows a shift and scale of the input; the ablation variants run; a trained model beats the last value on a noisy sine |
| `test_forecaster.py` | `farm_forecast` in its three modes (fallback, per-request, pretrained); missing values; short histories and long horizons; checkpoint from an environment variable; the diagnostics log |
| `test_options.py` | the optional parts: scale floor, loss choice, level anchor, spectral loss, patch tokens, cross-channel attention for multivariate input |

The tests use small synthetic series and run on a CPU in about two minutes.
