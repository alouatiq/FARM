# Benchmarks

## Protocol

| | |
|---|---|
| Datasets | ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity, Traffic, Exchange, ILI (THUML Time-Series-Library versions) |
| Splits | chronological; ETT 12 / 4 / 4 months, the others 70 / 10 / 20 % |
| Scaling | z-score with training statistics; errors reported on the scaled data |
| Lookback | 336 steps (ILI 104) |
| Horizons | 96, 192, 336, 720 (ILI 24, 36, 48, 60) |
| Seeds | 5 per model and setting |
| Baselines | PatchTST, iTransformer, TimeMixer, DLinear, DLinear with per-window normalisation, last value |
| FARM setting | chosen per dataset on validation data only (`benchmarks/results/farm_selected.json`) |

## Results

![Mean rank](../assets/benchmark_rank.png)

![FARM MAE relative to each baseline](../assets/benchmark_mae_map.png)

Mean rank over the 36 dataset/horizon pairs (1 = best of six):

| Model | MAE | MSE |
|---|:---:|:---:|
| **FARM** | **1.72** | **2.19** |
| PatchTST | 2.69 | 2.69 |
| DLinear + normalisation | 2.89 | 3.33 |
| TimeMixer | 4.08 | 3.94 |
| DLinear | 4.78 | 4.39 |
| iTransformer | 4.83 | 4.44 |

Reading the results:

- FARM's MAE is lower than PatchTST's in 29 of 36 pairs (Wilcoxon p = 0.004). For MSE the difference is not
  significant (p = 0.53).
- DLinear with per-window normalisation is the closest simple model, about 2 % behind FARM.
- Exchange behaves like a random walk: the last observed value is the best forecast there.
- TimeMixer diverged in one Electricity seed and iTransformer is weak on Traffic in this setup; both show up as
  outliers.

All tables with mean ± std: `benchmarks/results/summary.md`. Every run: `benchmarks/results/results.csv`.

## Reproduce

```bash
pip install -e ".[benchmarks]"
python benchmarks/benchmark_public.py --datasets ETTh1 --horizons 96 --models naive,dlinear,farm --seeds 0
python benchmarks/select_farm_public.py      # choose FARM's setting on validation data
python benchmarks/summarize.py               # summary tables
python assets/make_figures.py                # figures
```
