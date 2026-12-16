# Benchmarks (public data)

| Script | What it does |
|---|---|
| `benchmark_public.py` | trains and tests FARM and the baselines on the public datasets; writes results.csv and summary.md |
| `select_farm_public.py` | chooses FARM's setting per dataset on validation data only |
| `tune_farm_public.py` | design search on validation data |
| `summarize.py` | builds `results/summary.md` (main table, mean ranks, ablations) from `results/results.csv` |

Data: the standard versions of the datasets (THUML Time-Series-Library, CC BY 4.0) go to `data/` and are
downloaded on first use. `BENCH_DATA` and `BENCH_OUT` change the data and output folders.

Protocol: lookback 336 (ILI 104); horizons 96, 192, 336, 720 (ILI 24, 36, 48, 60); chronological splits
(ETT 12/4/4 months, the others 70/10/20 %); z-scoring with training statistics; five seeds; MSE and MAE on the
scaled test data. FARM's setting per dataset is chosen on validation data only.

## Results

`results/` holds the full run: 9 datasets × 4 horizons × 14 models × 5 seeds (`results.csv`), the FARM
setting chosen per dataset (`farm_selected.json`, `farm_selection.csv`) and the summary (`summary.md`).
