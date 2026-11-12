"""
Design and hyperparameter selection for FARM-TS on public benchmarks (article S1), on VALIDATION data only.

Each candidate setting is trained on several datasets and horizons and scored by its validation MSE relative to
DLinear trained under the same rules (ratio < 1 = better than DLinear). A candidate is kept only if it helps on
average over the datasets, so the design is not fitted to one dataset. Test data are never touched here.

Outputs (local): reports/s1_farm_benchmark/local/design_search.csv
Run:  third_party/venv_gpu/Scripts/python packages/FARM/benchmarks/tune_farm_public.py --candidates base,lb512,mse
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import benchmark_public as bp  # noqa: E402

from farm import FARMTS, FARMTSConfig  # noqa: E402

GRIDS = {
    "g1": [("ETTh1", 96), ("ETTh1", 336), ("ETTm1", 96), ("ETTm1", 336), ("Weather", 96), ("Weather", 336)],
    # round 4: one pair per data type, including the ones where FARM lost on seed 0 (ETTh2, Exchange)
    "g2": [("ETTh1", 336), ("ETTh2", 336), ("ETTm1", 96), ("Weather", 96), ("Exchange", 192), ("ILI", 24)],
}
BASE = dict(bp.FARM_BASE, lr=bp.FARM_LR, lookback=336, min_scale=0.0, patch_len=0, patch_stride=8, anchor="mean",
            freq_loss=0.0)
CANDIDATES = {  # name -> changes to BASE
    "base": {},
    "mse": dict(loss="mse"),
    "lb512": dict(lookback=512),
    "lb720": dict(lookback=720),
    "d64": dict(d_model=64),
    "bands3": dict(n_bands=3),
    "bands4": dict(n_bands=4),
    "depth2": dict(max_depth=2),
    "drop0.1": dict(dropout=0.1),
    "lr1e-3": dict(lr=1e-3),
    # floor of the per-window scale (z-score units): flat windows (e.g. rain in Weather) otherwise blow up
    "floor0.1": dict(min_scale=0.1),
    "floor0.1_mse": dict(min_scale=0.1, loss="mse"),
    # round 2: patch tokens inside each band (token mixing + the same weight-tied block)
    "patch16": dict(min_scale=0.1, patch_len=16, patch_stride=8),
    "patch16_d64": dict(min_scale=0.1, patch_len=16, patch_stride=8, d_model=64),
    "patch16_b3": dict(min_scale=0.1, patch_len=16, patch_stride=8, n_bands=3),
    # round 3: the losses sit on ETTh1 (small) and long horizons, which points to overfitting
    "f_depth2": dict(min_scale=0.1, max_depth=2),
    "f_drop0.4": dict(min_scale=0.1, dropout=0.4),
    "f_depth2_drop0.4": dict(min_scale=0.1, max_depth=2, dropout=0.4),
    # round 4: level anchor and spectral loss
    "anchor_last": dict(anchor="last"),
    "anchor_learn": dict(anchor="learn"),
    "freq0.5": dict(freq_loss=0.5),
    "freq1.0": dict(freq_loss=1.0),
    "learn_freq0.5": dict(anchor="learn", freq_loss=0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", default="g1")
    a = ap.parse_args()
    torch.set_num_threads(6)
    out = bp.OUT / ("design_search.csv" if a.grid == "g1" else f"design_search_{a.grid}.csv")
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["candidate"], r["dataset"], r["horizon"]) for r in rows}
    ref = {}  # DLinear validation MSE per (dataset, horizon, lookback)
    for name in a.candidates.split(","):
        cfg = dict(BASE, **CANDIDATES[name])
        for ds, H in GRIDS[a.grid]:
            if (name, ds, H) in done:
                continue
            L = 104 if ds == "ILI" else cfg["lookback"]
            tr, va, _ = bp.splits(ds, L, H)
            if (ds, H, L) not in ref:
                dl = bp.train(bp.DLinear(L, H), tr, va, a.seed, 1e-3)
                ref[(ds, H, L)] = bp.evaluate(dl, va)[0]
            t0 = time.time()
            m = FARMTS(FARMTSConfig(lookback=L, horizon=H, n_bands=cfg["n_bands"], d_model=cfg["d_model"],
                                    max_depth=cfg["max_depth"], dropout=cfg["dropout"], loss=cfg["loss"],
                                    min_scale=cfg["min_scale"], patch_len=cfg["patch_len"],
                                    patch_stride=cfg["patch_stride"], anchor=cfg["anchor"],
                                    freq_loss=cfg["freq_loss"]))
            m = bp.train(m, tr, va, a.seed, cfg["lr"])
            v = bp.evaluate(m, va)[0]
            rows.append({"candidate": name, "dataset": ds, "horizon": H, "val_MSE": v, "dlinear_val_MSE": ref[(ds, H, L)],
                         "ratio_to_dlinear": v / ref[(ds, H, L)], "config": json.dumps(cfg), "seconds": time.time() - t0})
            print(f"{name:8s} {ds:7s} H={H:3d}: val MSE {v:.4f}  DLinear {ref[(ds, H, L)]:.4f}  "
                  f"ratio {v / ref[(ds, H, L)]:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    print("\n== mean ratio to DLinear on validation (lower is better)")
    print(df.groupby("candidate")["ratio_to_dlinear"].agg(["mean", "count"]).sort_values("mean").round(4).to_string())
    if "base" in set(df.candidate):  # FARM variants against FARM base: the normalisation effect cancels out here
        b = df[df.candidate == "base"].set_index(["dataset", "horizon"])["val_MSE"]
        df["ratio_to_base"] = df.val_MSE.values / b.reindex(list(zip(df.dataset, df.horizon))).values
        print("\n== mean ratio to FARM base on validation (lower is better)")
        print(df.pivot_table(index="candidate", columns="dataset", values="ratio_to_base").assign(
            mean=lambda t: t.mean(axis=1)).sort_values("mean").round(3).to_string())


if __name__ == "__main__":
    main()
