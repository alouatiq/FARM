# Reading the bands and the depth

![Band split of a synthetic window](../assets/band_decomposition.png)

```python
from farm import diagnostics

d = diagnostics(model, X_test)
d["band_weights"]      # (N, K): how much each band contributes, 0 to 1
d["expected_depth"]    # (N, K): average number of block applications (with the depth gate)
d["resonance"]         # (N, K): similarity of the window to each band's template
```

- **Band weights** show which time scale drives the forecast. A drift shows up in band 1, a daily cycle in a
  middle band, noise in the last band.
- **Expected depth** is a difficulty signal. Windows that need more steps than usual are often the ones where
  the process changes; a rise of the depth over time is worth a look.
- With `FARM_DIAG_LOG=/path/diag.csv` every call of `farm_forecast` appends one row with these values.
