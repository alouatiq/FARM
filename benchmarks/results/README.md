# benchmarks/results

The complete public benchmark behind the README figures and tables.

| File | Contents |
|---|---|
| `results.csv` | every run: dataset, lookback, horizon, model, seed, test MSE, test MAE, training seconds, device (9 datasets × 4 horizons × 14 model variants × 5 seeds) |
| `summary.md` | tables of mean ± std over seeds, mean ranks and ablations, built by `../summarize.py` |
| `farm_selection.csv` | validation MSE of every FARM candidate setting per dataset |
| `farm_selected.json` | the setting chosen for each dataset (lowest validation MSE); used by the model `farm_sel` |

Model names in `results.csv`: `farm_sel` is FARM with the chosen setting (the one reported), `farm` the single
fixed setting, `farm_sel_k1` / `farm_sel_nores` / `farm_sel_nomix` the ablations (one band, no band weights, no
channel attention), `dlinear_norm` DLinear with per-window normalisation, `naive` the last observed value.

All numbers are on z-scored public data; no other data are used.
