"""
Summary tables of the public benchmark (results/results.csv -> results/summary.md).

Main table: test MSE and MAE, mean ± std over seeds, for FARM (setting chosen per dataset on validation data)
and the baselines; mean rank over all dataset/horizon pairs; FARM ablations (one band, no resonance, no
cross-channel step) relative to the selected FARM.

Run:  python benchmarks/summarize.py [--results benchmarks/results/results.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MAIN = ["farm_sel", "patchtst", "itransformer", "timemixer", "dlinear_norm", "dlinear", "naive"]
NAMES = {"farm_sel": "FARM", "patchtst": "PatchTST", "itransformer": "iTransformer", "timemixer": "TimeMixer",
         "dlinear_norm": "DLinear (norm.)", "dlinear": "DLinear", "naive": "Last value"}
ABLATIONS = {"farm_sel_k1": "one band", "farm_sel_nores": "no resonance", "farm_sel_nomix": "no cross-channel step"}
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic", "Exchange", "ILI"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results" / "results.csv"))
    a = ap.parse_args()
    d = pd.read_csv(a.results)
    out = Path(a.results).with_name("summary.md")
    g = d.groupby(["dataset", "horizon", "model"])[["MSE", "MAE"]].agg(["mean", "std"])
    md = ["# Public benchmark: summary", "",
          f"Test MSE / MAE on z-scored data, mean ± std over {d.seed.nunique()} seeds. "
          "FARM = setting chosen per dataset on validation data (`results/farm_selected.json`).", ""]
    for metric in ("MSE", "MAE"):
        rows = []
        for ds in [x for x in ORDER if x in set(d.dataset)]:
            for h in sorted(d[d.dataset == ds].horizon.unique()):
                row = {"dataset": ds, "H": h}
                for m in MAIN:
                    if (ds, h, m) in g.index:
                        mu, sd = g.loc[(ds, h, m), (metric, "mean")], g.loc[(ds, h, m), (metric, "std")]
                        row[NAMES[m]] = f"{mu:.3f} ± {sd:.3f}"
                rows.append(row)
        md += [f"## {metric}", "", pd.DataFrame(rows).to_markdown(index=False), ""]
        means = g[(metric, "mean")].unstack("model")[[m for m in MAIN if m != "naive"]]
        rank = means.rank(axis=1).mean().rename(NAMES).sort_values()
        md += [f"Mean rank by {metric} over {len(means)} dataset/horizon pairs (1 = best): "
               + ", ".join(f"{k} {v:.2f}" for k, v in rank.items()), ""]
    m = g[("MSE", "mean")].unstack("model")
    abl = {name: ((m[k] / m["farm_sel"] - 1) * 100).mean() for k, name in ABLATIONS.items() if k in m}
    md += ["## Ablations", "", "Mean change of test MSE when a part is removed from the selected FARM "
           "(positive = the part helps):", ""]
    md += [f"- {name}: {v:+.2f} %" for name, v in abl.items()] + [""]
    out.write_text("\n".join(md), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
