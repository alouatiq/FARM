"""
Per-dataset choice of the FARM-TS setting for article S1, on VALIDATION data only.

For every dataset, each candidate in benchmark_public.FARM_CANDIDATES (depth gate on/off, width 32/128,
cross-channel resonance on/off) is trained once (seed 0) at a short and a long horizon. The candidate with the lowest
mean validation MSE is written to farm_selected.json and used by the model "farm_sel" in benchmark_public.py.
The authors of PatchTST, iTransformer and TimeMixer also set their models per dataset; here the choice is made by a
fixed rule on validation data, and test data are never used.

Outputs (in the benchmark output folder): farm_selection.csv, farm_selected.json
Run:  python packages/FARM/benchmarks/select_farm_public.py --datasets ETTh1,ETTh2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import benchmark_public as bp  # noqa: E402

from farm import FARMTS, FARMTSConfig  # noqa: E402

ALL = "ETTh1,ETTh2,ETTm1,ETTm2,Weather,Exchange,ILI,Electricity,Traffic"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=ALL)
    ap.add_argument("--candidates", default=",".join(bp.FARM_CANDIDATES))
    a = ap.parse_args()
    bp.OUT.mkdir(parents=True, exist_ok=True)
    out = bp.OUT / "farm_selection.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["dataset"], r["horizon"], r["candidate"]) for r in rows}
    for ds in a.datasets.split(","):
        L = 104 if ds == "ILI" else 336
        for H in ((24, 48) if ds == "ILI" else (96, 336)):
            tr, va, _ = bp.splits(ds, L, H)
            for name in a.candidates.split(","):
                if (ds, H, name) in done:
                    continue
                t0 = time.time()
                kw = dict(bp.FARM_BASE, **bp.FARM_CANDIDATES[name])
                m = bp.train(FARMTS(FARMTSConfig(lookback=L, horizon=H, **kw)), tr, va, 0, bp.FARM_LR)
                v = bp.evaluate(m, va)[0]
                rows.append({"dataset": ds, "horizon": H, "candidate": name, "val_MSE": v,
                             "seconds": time.time() - t0})
                print(f"{ds:11s} H={H:3d} {name:12s} val MSE {v:.4f} ({time.time() - t0:.0f} s)", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
        write_choice(pd.DataFrame(rows))
        bp.git_push(f"FARM selection: {ds} done")


def write_choice(df: pd.DataFrame):
    """Choice per dataset: the candidate with the lowest validation MSE averaged over the two horizons
    (each horizon divided by its best value first, so the long horizon does not dominate)."""
    df = df.copy()
    df["rel"] = df.val_MSE / df.groupby(["dataset", "horizon"]).val_MSE.transform("min")
    n_h = df.groupby(["dataset", "candidate"]).horizon.nunique()
    score = df.groupby(["dataset", "candidate"]).rel.mean()[n_h == 2]
    choice = {ds: s.idxmin()[1] for ds, s in score.groupby(level=0)}
    (bp.OUT / "farm_selected.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("selected:", choice, flush=True)


if __name__ == "__main__":
    main()
