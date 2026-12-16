# src

Source code of the `farm` Python package (installed with `pip install -e .` from the repository root).

| File | Contents |
|---|---|
| `farm/model.py` | the model: `FARMTSConfig` (settings), `SpectralProjector` (exact FFT band split), the band networks with weight-tied recursion and depth gate, `FARMTS`, and the helpers `make_windows`, `fit`, `predict`, `diagnostics` |
| `farm/forecaster.py` | `farm_forecast`, the one-call forecaster with a 95 % interval, plus `save_checkpoint` / `load_checkpoint` |
| `farm/__init__.py` | the public API and the version number |

Dependencies: NumPy and PyTorch only. See [docs/api.md](../docs/api.md) for every function.
