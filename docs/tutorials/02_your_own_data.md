# Forecasting your own data

```python
import numpy as np
from farm import FARMTS, FARMTSConfig, make_windows, fit, predict, save_checkpoint, farm_forecast

series = np.loadtxt("my_sensor.csv", dtype=np.float32)
X, Y = make_windows(series, lookback=336, horizon=96)
a, b = int(0.7 * len(X)), int(0.8 * len(X))          # keep time order: train / validation / test

model = FARMTS(FARMTSConfig(lookback=336, horizon=96, n_bands=4))
fit(model, X[:a], Y[:a], X[a:b], Y[a:b], epochs=40, patience=6)
mae = np.abs(predict(model, X[b:]) - Y[b:]).mean()

save_checkpoint(model, X[a:b], Y[a:b], "model.pt")   # stores the error spread for the 95 % interval
result = farm_forecast(series[-336:], horizon=96, checkpoint="model.pt")
```

Useful settings in `FARMTSConfig`:

| Field | Default | Meaning |
|---|---|---|
| `n_bands` | 4 | number of frequency bands (1 = no split) |
| `max_depth` | 4 | how many times a band block can be applied |
| `d_model` | 64 | width of each band network |
| `use_gate` | True | adaptive depth; False uses the last depth |
| `use_resonance` | True | band weights from spectral templates; False fixes them at 1 |
| `channel_mix` | 0 | attention heads across channels (input shape (B, C, L)) |

Try the optional parts on validation data and keep them only if they help; on most public datasets they change
the error by less than one per cent.
