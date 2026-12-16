"""
Figures for the README and the documentation.

  band_decomposition.png   a SYNTHETIC window (slow trend + daily-like cycle + fast cycle + noise) and its FARM
                           bands; the bands add up exactly to the window
  benchmark_rank.png       mean rank of every model over the 36 dataset/horizon pairs (MSE and MAE)
  benchmark_mae_map.png    MAE of FARM relative to each baseline, per dataset (mean over the four horizons)
  benchmark_cost.png       mean MAE rank against the median training time of one run

The benchmark figures are made from benchmarks/results/results.csv (public datasets only).

Run:  python assets/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from farm import SpectralProjector  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results" / "results.csv"
MODELS = ["farm_sel", "patchtst", "dlinear_norm", "timemixer", "dlinear", "itransformer"]
NAMES = {"farm_sel": "FARM", "patchtst": "PatchTST", "dlinear_norm": "DLinear + norm.", "timemixer": "TimeMixer",
         "dlinear": "DLinear", "itransformer": "iTransformer"}
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic", "Exchange", "ILI"]
FARM_C, OTHER_C, INK, GRID = "#1f6f8b", "#9aa5b1", "#22303c", "#e6e9ec"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})


def _save(fig, name: str) -> None:
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def band_decomposition(lookback: int = 336, n_bands: int = 4) -> None:
    rng = np.random.default_rng(0)
    t = np.arange(lookback)
    x = 0.004 * t + np.sin(2 * np.pi * t / 96) + 0.4 * np.sin(2 * np.pi * t / 12) + 0.25 * rng.standard_normal(lookback)
    bands, _ = SpectralProjector(lookback, n_bands)(torch.tensor(x, dtype=torch.float32)[None])
    bands = bands[0].numpy()
    fig, axes = plt.subplots(n_bands + 1, 1, figsize=(8, 6.2), sharex=True)
    axes[0].plot(t, x, color=INK, lw=1)
    axes[0].plot(t, bands.sum(0), color=FARM_C, lw=1, ls="--")
    axes[0].set_ylabel("window", fontsize=9)
    names = ["band 1\n(slowest)"] + [f"band {k + 1}" for k in range(1, n_bands - 1)] + [f"band {n_bands}\n(fastest)"]
    for k in range(n_bands):
        axes[k + 1].plot(t, bands[k], color=FARM_C, lw=1)
        axes[k + 1].set_ylabel(names[k], fontsize=9)
    for ax in axes:
        ax.grid(axis="y", color=GRID)
    axes[-1].set_xlabel("time step")
    axes[0].set_title("Synthetic window (black) and the sum of its bands (dashed): the split loses nothing",
                      fontsize=10, loc="left")
    fig.tight_layout()
    _save(fig, "band_decomposition.png")


def _main_table() -> pd.DataFrame:
    d = pd.read_csv(RESULTS)
    d = d[d.model.isin(MODELS)]
    return d.groupby(["dataset", "horizon", "model"], as_index=False)[["MSE", "MAE", "seconds"]].mean()


def _ranks(m: pd.DataFrame, metric: str) -> pd.Series:
    r = m.pivot_table(index=["dataset", "horizon"], columns="model", values=metric).rank(axis=1)
    return r.mean().reindex(MODELS)


def benchmark_rank(m: pd.DataFrame) -> None:
    mse, mae = _ranks(m, "MSE"), _ranks(m, "MAE")
    order = mae.sort_values(ascending=False).index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, k in enumerate(order):
        c = FARM_C if k == "farm_sel" else OTHER_C
        ax.plot([mae[k], mse[k]], [i, i], color=c, lw=2, alpha=0.5)
        ax.scatter(mse[k], i, s=110, color="white", edgecolor=c, lw=2, zorder=3, marker="o")
        ax.scatter(mae[k], i, s=45, color=c, zorder=4, marker="o")
        ax.text(max(mae[k], mse[k]) + 0.12, i, f"MAE {mae[k]:.2f}   MSE {mse[k]:.2f}", va="center", fontsize=8.5,
                color=INK)
    ax.set_yticks(y, [NAMES[k] for k in order])
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "FARM":
            lbl.set_fontweight("bold")
    ax.set_xlim(1, 6.6)
    ax.set_xlabel("mean rank over 36 dataset/horizon pairs (1 = best of six)")
    ax.grid(axis="x", color=GRID)
    ax.scatter([], [], s=45, color=INK, label="MAE")
    ax.scatter([], [], s=110, color="white", edgecolor=INK, lw=2, label="MSE")
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
    ax.set_title("Mean rank on 9 public datasets, 4 horizons each, 5 seeds", fontsize=10, loc="left")
    _save(fig, "benchmark_rank.png")


def benchmark_mae_map(m: pd.DataFrame) -> None:
    p = m.pivot_table(index=["dataset", "horizon"], columns="model", values="MAE")
    base = [k for k in MODELS if k != "farm_sel"]
    rel = pd.DataFrame({k: 100 * (p["farm_sel"] / p[k] - 1) for k in base})
    rel = rel.groupby(level="dataset").mean().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    lim = 15
    im = ax.imshow(rel.clip(-lim, lim).values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel.values[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 9 else INK)
    ax.set_xticks(range(len(base)), [NAMES[k] for k in base], rotation=20, ha="right")
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("FARM MAE vs baseline, %  (blue = FARM lower)")
    cb.outline.set_visible(False)
    ax.set_title("Where FARM gains and where it loses (MAE, mean over 4 horizons)", fontsize=10, loc="left")
    _save(fig, "benchmark_mae_map.png")


def benchmark_cost(m: pd.DataFrame) -> None:
    mae = _ranks(m, "MAE")
    sec = m.groupby("model").seconds.median().reindex(MODELS)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for k in MODELS:
        c = FARM_C if k == "farm_sel" else OTHER_C
        ax.scatter(sec[k], mae[k], s=110 if k == "farm_sel" else 70, color=c, zorder=3)
        ax.annotate(NAMES[k], (sec[k], mae[k]), xytext=(7, 4), textcoords="offset points", fontsize=9,
                    fontweight="bold" if k == "farm_sel" else "normal", color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("median training time of one run, s (log scale, one GPU; indicative)")
    ax.set_ylabel("mean MAE rank (lower = better)")
    ax.invert_yaxis()
    ax.grid(color=GRID)
    ax.set_title("Accuracy against training cost", fontsize=10, loc="left")
    _save(fig, "benchmark_cost.png")


if __name__ == "__main__":
    band_decomposition()
    if RESULTS.exists():
        table = _main_table()
        benchmark_rank(table)
        benchmark_mae_map(table)
        benchmark_cost(table)
    print("figures in", HERE)
