# Benchmarks (public data)

| Script | What it does |
|---|---|
| `benchmark_public.py` | trains and tests FARM and the baselines on the public datasets; writes results.csv and summary.md |
| `select_farm_public.py` | chooses FARM's setting per dataset on validation data only |
| `tune_farm_public.py` | design search on validation data |

Data: inside the research workspace the datasets come from its `data/public/`; stand-alone they go to `data/`
(downloaded on first use). `BENCH_DATA` and `BENCH_OUT` override the folders.
