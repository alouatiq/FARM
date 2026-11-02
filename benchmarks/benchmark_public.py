"""
Public-benchmark evaluation of FARM-TS (article S1). No industrial data.

Protocol (as in Informer / Autoformer / DLinear / PatchTST, so numbers are comparable with published tables)
  datasets  standard versions from the THUML Time-Series-Library (Hugging Face, CC BY 4.0), in data/public/:
            ETTh1, ETTh2 (hourly), ETTm1, ETTm2 (15 min): splits 12 / 4 / 4 months;
            Weather (21), Electricity (321), Traffic (862), Exchange (8), ILI (7): splits 70 / 10 / 20 %
  scaling   z-score per channel with the statistics of the training part
  setting   multivariate input, channel-independent models (each channel is one series; weights shared)
  windows   lookback L = 336 (ILI: 104), horizons {96, 192, 336, 720} (ILI: {24, 36, 48, 60}); windows are cut on
            the fly, so the large datasets fit in memory; all test windows (stride 1) are scored
  training  Adam, early stopping on validation loss; an epoch draws at most MAX_TRAIN windows at random (the same
            rule for every model), so Electricity and Traffic are tractable on one consumer GPU
  metrics   MSE and MAE on the z-scored data, averaged over windows, steps and channels

Models
  naive    last value repeated
  dlinear  DLinear (Zeng et al., 2023): moving-average trend/remainder split, one linear map each
  dlinear_norm  the same DLinear inside FARM's per-window normalisation (separates the effect of normalisation)
  patchtst PatchTST (Nie et al., 2023) re-implemented, authors' settings; patchtst_s = its small configuration
  itransformer  iTransformer (Liu et al., 2024) re-implemented, authors' settings (multivariate: attention across channels)
  timemixer     TimeMixer (Wang et al., 2024) re-implemented, authors' settings (channel-independent)
  farm_sel FARM-TS with the setting chosen for each dataset on validation (select_farm_public.py);
           farm_sel_k1 / farm_sel_nores / farm_sel_nomix are its ablations
  farm     FARM-TS (src/farm/model.py), setting FARM_BASE selected on ETTh1 validation; farm_k1, farm_nogate,
           farm_nores are the ablations (one spectral band, no depth gate, no resonance)

Outputs (local): reports/s1_farm_benchmark/local/{results.csv, summary.md}
Run:  python packages/FARM/benchmarks/benchmark_public.py --datasets ETTh1 --horizons 96 --models naive,dlinear,farm --seeds 0
      (GPU: third_party/venv_gpu/Scripts/python packages/FARM/benchmarks/benchmark_public.py ...)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
FARM_ROOT = HERE.parent
sys.path.insert(0, str(FARM_ROOT / "src"))
# Inside the research workspace (packages/FARM) data and results live in its data/ and reports/ folders;
# as a stand-alone repository FARM uses its own data/ and results/. BENCH_DATA / BENCH_OUT override both.
RESEARCH = FARM_ROOT.parents[1]
IN_RESEARCH = (RESEARCH / "data" / "public").is_dir()
from farm import FARMTS, FARMTSConfig  # noqa: E402

DATA = Path(os.environ.get("BENCH_DATA", RESEARCH / "data" / "public" if IN_RESEARCH else FARM_ROOT / "data"))
OUT = Path(os.environ.get("BENCH_OUT", RESEARCH / "reports" / "s1_farm_benchmark" / "local" if IN_RESEARCH
                          else FARM_ROOT / "results"))
# FARM setting selected on the validation part of ETTh1, H = 96 (packages/FARM/benchmarks/tune_farm_public.py), then kept fixed
FARM_BASE = dict(d_model=32, n_bands=2, max_depth=4, dropout=0.2, loss="huber")
FARM_LR = 5e-4
MAX_TRAIN = 200_000     # windows drawn per training epoch (all of them when the training part is smaller)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HF = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
FILES = {"ETTh1": "ETT-small/ETTh1.csv", "ETTh2": "ETT-small/ETTh2.csv", "ETTm1": "ETT-small/ETTm1.csv",
         "ETTm2": "ETT-small/ETTm2.csv", "Weather": "weather/weather.csv", "Electricity": "electricity/electricity.csv",
         "Traffic": "traffic/traffic.csv", "Exchange": "exchange_rate/exchange_rate.csv",
         "ILI": "illness/national_illness.csv"}


# ── Data ─────────────────────────────────────────────────────────────────────


def load(name: str) -> np.ndarray:
    DATA.mkdir(parents=True, exist_ok=True)
    f = DATA / Path(FILES[name]).name
    if not f.exists():
        urllib.request.urlretrieve(f"{HF}/{FILES[name]}", f)
    return pd.read_csv(f).drop(columns="date").to_numpy(np.float32)


def borders(name: str, n: int, L: int):
    m = {"ETTh": 30 * 24, "ETTm": 30 * 24 * 4}.get(name[:4])
    if m:
        tr, va, te = 12 * m, 4 * m, 4 * m
        return (0, tr), (tr - L, tr + va), (tr + va - L, tr + va + te)
    tr, te = int(0.7 * n), int(0.2 * n)
    va = n - tr - te
    return (0, tr), (tr - L, tr + va), (n - te - L, n)


class Windows:
    """Channel-independent windows of one split, cut on demand: index i -> (time t, channel c)."""

    def __init__(self, z: np.ndarray, L: int, H: int):
        # the whole split sits on the GPU, so windows are cut there and the CPU stays free
        self.z, self.L, self.H = torch.from_numpy(np.ascontiguousarray(z.T)).to(DEVICE), L, H   # (C, T)
        C, T = self.z.shape
        self.n_t = max(T - L - H + 1, 0)
        self.n = self.n_t * C

    def get(self, idx: torch.Tensor):
        idx = idx.to(DEVICE)
        c, t = idx // self.n_t, idx % self.n_t
        span = t.unsqueeze(1) + torch.arange(self.L + self.H, device=DEVICE)
        w = self.z[c.unsqueeze(1), span]
        return w[:, :self.L], w[:, self.L:]

    def get_t(self, t: torch.Tensor):
        """All channels of the windows that start at times t: (B, C, L) and (B, C, H)."""
        t = t.to(DEVICE)
        span = t.unsqueeze(1) + torch.arange(self.L + self.H, device=DEVICE)      # (B, L+H)
        w = self.z[:, span].permute(1, 0, 2)                                       # (B, C, L+H)
        return w[..., :self.L], w[..., self.L:]


def is_mv(model) -> bool:
    """Multivariate models see all channels of a window at once."""
    return bool(getattr(model, "multivariate", False))


def splits(name: str, L: int, H: int):
    raw = load(name)
    (a, b), (c, d), (e, f) = borders(name, len(raw), L)
    mu, sd = raw[a:b].mean(0), raw[a:b].std(0) + 1e-8
    z = (raw - mu) / sd
    return Windows(z[a:b], L, H), Windows(z[c:d], L, H), Windows(z[e:f], L, H)


# ── Models ───────────────────────────────────────────────────────────────────


class DLinear(nn.Module):
    """Zeng et al. (2023): x = trend (moving average, kernel 25) + remainder; one linear map each."""

    def __init__(self, L: int, H: int, kernel: int = 25):
        super().__init__()
        self.pad = (kernel - 1) // 2
        self.avg = nn.AvgPool1d(kernel, stride=1)
        self.trend = nn.Linear(L, H)
        self.season = nn.Linear(L, H)

    def forward(self, x):  # (B, L)
        xp = torch.cat([x[:, :1].repeat(1, self.pad), x, x[:, -1:].repeat(1, self.pad)], dim=1)
        t = self.avg(xp.unsqueeze(1)).squeeze(1)
        return self.trend(t) + self.season(x - t)


class NormDLinear(nn.Module):
    """DLinear inside the same per-window normalisation as FARM (RevIN-style, as PatchTST and iTransformer use)."""

    def __init__(self, L: int, H: int, min_scale: float = 0.1):
        super().__init__()
        self.m, self.min_scale = DLinear(L, H), min_scale

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sd = x.std(-1, keepdim=True).clamp_min(self.min_scale) + 1e-5
        return self.m((x - mu) / sd) * sd + mu


class PatchTST(nn.Module):
    """Re-implementation of PatchTST (Nie et al., ICLR 2023), channel-independent supervised version:
    per-window normalisation (RevIN), patches of length P with stride S (end padded by repeating the last value),
    linear patch embedding + learned positions, Transformer encoder, flatten head. Settings follow the authors'
    scripts: small model for ETTh / ILI, large model otherwise."""

    def __init__(self, L: int, H: int, small: bool, patch: int = 16, stride: int = 8):
        super().__init__()
        d, heads, ff, drop = (16, 4, 128, 0.3) if small else (128, 16, 256, 0.2)
        self.P, self.S = patch, stride
        n = (L - patch) // stride + 2
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        self.drop = nn.Dropout(drop)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.head = nn.Linear(n * d, H)

    def forward(self, x):  # (B, L)
        mu, sd = x.mean(-1, keepdim=True), x.std(-1, keepdim=True) + 1e-5
        z = (x - mu) / sd
        z = torch.cat([z, z[:, -1:].repeat(1, self.S)], dim=1).unfold(-1, self.P, self.S)   # (B, N, P)
        h = self.enc(self.drop(self.embed(z) + self.pos))
        return self.head(h.flatten(1)) * sd + mu


class ITransformer(nn.Module):
    """Re-implementation of iTransformer (Liu et al., ICLR 2024): each channel's whole lookback window is one token,
    attention runs across channels, a linear map gives the horizon. Per-window normalisation as in the paper.
    Time-stamp covariate tokens are not used (no model in this benchmark gets calendar features)."""
    multivariate = True

    def __init__(self, L: int, H: int, d: int = 128, layers: int = 2, heads: int = 8, ff: int | None = None,
                 drop: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(L, d)
        self.drop = nn.Dropout(drop)
        layer = nn.TransformerEncoderLayer(d, heads, ff or d, drop, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False, norm=nn.LayerNorm(d))
        self.head = nn.Linear(d, H)

    def forward(self, x):  # (B, C, L)
        mu, sd = x.mean(-1, keepdim=True), x.std(-1, keepdim=True) + 1e-5
        h = self.enc(self.drop(self.embed((x - mu) / sd)))
        return self.head(h) * sd + mu


class TimeMixer(nn.Module):
    """Re-implementation of TimeMixer (Wang et al., ICLR 2024), channel-independent long-term setting:
    the window is average-pooled into M+1 scales; Past-Decomposable-Mixing blocks split every scale into seasonal and
    trend parts (moving average, kernel 25), mix seasons bottom-up (fine -> coarse) and trends top-down
    (coarse -> fine) with MLPs along time; Future-Multipredictor-Mixing sums one linear predictor per scale."""

    def __init__(self, L: int, H: int, d: int = 16, ff: int = 32, layers: int = 2, scales: int = 3, kernel: int = 25,
                 drop: float = 0.1):
        super().__init__()
        self.lens = [L // 2 ** m for m in range(scales + 1)]
        self.pool = nn.AvgPool1d(2)
        self.embed = nn.Conv1d(1, d, 3, padding=1, padding_mode="circular")
        self.kernel = kernel

        def mlp(a, b):
            return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))

        self.blocks = nn.ModuleList()
        for _ in range(layers):
            blk = nn.Module()
            blk.down = nn.ModuleList(mlp(self.lens[m], self.lens[m + 1]) for m in range(scales))
            blk.up = nn.ModuleList(mlp(self.lens[m + 1], self.lens[m]) for m in range(scales))
            blk.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
            self.blocks.append(blk)
        self.predict = nn.ModuleList(nn.Linear(n, H) for n in self.lens)
        self.proj = nn.Linear(d, 1)

    def decomp(self, x):  # x (B, T, d): moving average along time
        pad = (self.kernel - 1) // 2
        xp = torch.cat([x[:, :1].expand(-1, pad, -1), x, x[:, -1:].expand(-1, pad, -1)], dim=1)
        trend = nn.functional.avg_pool1d(xp.transpose(1, 2), self.kernel, stride=1).transpose(1, 2)
        return x - trend, trend

    def forward(self, x):  # (B, L)
        mu, sd = x.mean(-1, keepdim=True), x.std(-1, keepdim=True) + 1e-5
        z = ((x - mu) / sd).unsqueeze(1)                                  # (B, 1, L)
        zs = [z]
        for _ in range(len(self.lens) - 1):
            zs.append(self.pool(zs[-1]))
        hs = [self.embed(v).transpose(1, 2) for v in zs]                  # each (B, T_m, d)
        for blk in self.blocks:
            parts = [self.decomp(h) for h in hs]
            season = [q[0] for q in parts]
            trend = [q[1] for q in parts]
            for m in range(len(hs) - 1):                                  # seasons: fine -> coarse
                season[m + 1] = season[m + 1] + blk.down[m](season[m].transpose(1, 2)).transpose(1, 2)
            for m in reversed(range(len(hs) - 1)):                        # trends: coarse -> fine
                trend[m] = trend[m] + blk.up[m](trend[m + 1].transpose(1, 2)).transpose(1, 2)
            hs = [h + blk.ffn(se + tr) for h, se, tr in zip(hs, season, trend)]
        y = sum(self.proj(self.predict[m](h.transpose(1, 2)).transpose(1, 2)).squeeze(-1) for m, h in enumerate(hs))
        return y * sd + mu


def forecast_of(model, x):
    out = model(x)
    return out["forecast"] if isinstance(out, dict) else out


def loss_of(model, x, y):
    if isinstance(model, FARMTS):
        return model.loss(model(x), y)
    return nn.functional.mse_loss(model(x), y)


@torch.no_grad()
def evaluate(model, ws: Windows, batch: int = 1024, max_n: int | None = None):
    """MSE and MAE over all windows (or the first max_n, for validation of the large datasets)."""
    model.eval()
    if is_mv(model):   # same windows and channels, taken a whole time step at a time
        C = ws.z.shape[0]
        n_t = ws.n_t if max_n is None else min(ws.n_t, max(1, max_n // C))
        ts = torch.arange(ws.n_t) if n_t == ws.n_t else \
            torch.from_numpy(np.random.default_rng(0).choice(ws.n_t, n_t, replace=False))
        se = ae = 0.0
        cnt = 0
        bt = max(1, batch // C)
        for i in range(0, n_t, bt):
            x, y = ws.get_t(ts[i:i + bt])
            p = forecast_of(model, x)
            se += float(((p - y) ** 2).sum())
            ae += float((p - y).abs().sum())
            cnt += y.numel()
        return se / cnt, ae / cnt
    n = ws.n if max_n is None else min(ws.n, max_n)
    idx_all = torch.arange(ws.n) if max_n is None or ws.n <= max_n else \
        torch.from_numpy(np.random.default_rng(0).choice(ws.n, max_n, replace=False))
    se = ae = 0.0
    cnt = 0
    for i in range(0, n, batch):
        x, y = ws.get(idx_all[i:i + batch])
        p = forecast_of(model, x)
        se += float(((p - y) ** 2).sum())
        ae += float((p - y).abs().sum())
        cnt += y.numel()
    return se / cnt, ae / cnt


def train(model, tr: Windows, va: Windows, seed: int, lr: float, epochs: int = 30, patience: int = 5,
          batch: int = 256):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state, bad = float("inf"), None, 0
    mv, C = is_mv(model), tr.z.shape[0]
    for _ in range(epochs):
        model.train()
        if mv:
            perm = torch.randperm(tr.n_t, generator=g)[:math.ceil(MAX_TRAIN / C)]
            step = max(1, batch // C)
        else:
            perm = torch.randperm(tr.n, generator=g)[:MAX_TRAIN]
            step = batch
        for i in range(0, len(perm), step):
            x, y = tr.get_t(perm[i:i + step]) if mv else tr.get(perm[i:i + step])
            loss = loss_of(model, x.to(DEVICE), y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        v, _ = evaluate(model, va, max_n=100_000)
        if v < best - 1e-7:
            best, bad, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


def build(name: str, L: int, H: int, ds: str = ""):
    if name == "dlinear":
        return DLinear(L, H), 1e-3
    if name == "dlinear_norm":
        return NormDLinear(L, H), 1e-3
    if name == "patchtst" and ds.startswith("ETTh"):
        return PatchTST(L, H, small=True), 1e-4
    if name == "patchtst":   # ILI: L = 104, patch 24, stride 2 and lr 2.5e-3 as in the authors' script
        if L < 200:
            return PatchTST(L, H, small=True, patch=24, stride=2), 2.5e-3
        return PatchTST(L, H, small=False), 1e-4
    if name == "patchtst_s":  # small configuration (ETTh1/ETTh2 in the authors' scripts)
        return PatchTST(L, H, small=True), 1e-4
    if name == "itransformer":   # settings from the authors' scripts
        d, layers, lr = ITR_SET.get(ds, (128, 2, 1e-4))
        return ITransformer(L, H, d=d, layers=layers), lr
    if name == "timemixer":      # settings from the authors' scripts (lr 0.01, 3 down-sampling layers of 2)
        d, ff, layers = TMX_SET.get(ds, (16, 32, 2))
        return TimeMixer(L, H, d=d, ff=ff, layers=layers), 1e-2
    kw = dict(FARM_BASE)
    if name.startswith("farm_sel"):   # FARM setting chosen for this dataset on validation (select_farm_public.py)
        kw.update(selected_farm(ds))
        name = "farm" + name[len("farm_sel"):]
    kw.update({"farm_k1": dict(n_bands=1), "farm_nogate": dict(use_gate=False),
               "farm_nores": dict(use_resonance=False), "farm_nomix": dict(channel_mix=0)}.get(name, {}))
    return FARMTS(FARMTSConfig(lookback=L, horizon=H, **kw)), FARM_LR


# (d_model, layers, lr) and (d_model, d_ff, layers) as in the iTransformer and TimeMixer long-term scripts
ITR_SET = {"ETTh1": (256, 2, 1e-4), "ETTh2": (128, 2, 1e-4), "ETTm1": (128, 2, 1e-4), "ETTm2": (128, 2, 1e-4),
           "Weather": (512, 3, 1e-4), "Electricity": (512, 3, 5e-4), "Traffic": (512, 4, 1e-3),
           "Exchange": (128, 2, 1e-4), "ILI": (128, 2, 1e-4)}
TMX_SET = {"Electricity": (16, 32, 3), "Traffic": (32, 64, 3)}
FARM_CANDIDATES = {   # searched per dataset on validation; the base setting is FARM_BASE
    "base": {}, "nogate": dict(use_gate=False), "d128": dict(d_model=128),
    "d128_nogate": dict(d_model=128, use_gate=False), "mix": dict(channel_mix=4),
    "mix_d128": dict(channel_mix=4, d_model=128)}


def selected_farm(ds: str) -> dict:
    f = OUT / "farm_selected.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run packages/FARM/benchmarks/select_farm_public.py first")
    return FARM_CANDIDATES[json.loads(f.read_text(encoding="utf-8"))[ds]]


class Naive(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.H = H

    def forward(self, x):
        return x[:, -1:].repeat(1, self.H)


def run_model(name, L, H, data, seed, ds=""):
    tr, va, te = data
    t0 = time.time()
    if name == "naive":
        model = Naive(H)
    else:
        model, lr = build(name, L, H, ds)
        model = train(model, tr, va, seed, lr)
    mse, mae = evaluate(model.to(DEVICE), te)
    return {"MSE": mse, "MAE": mae, "seconds": time.time() - t0, "device": DEVICE}


def git_push(msg: str):
    """BENCH_GIT_PUSH=1: commit and push the results folder, so the run can be followed from another computer."""
    if os.environ.get("BENCH_GIT_PUSH") != "1":
        return
    import subprocess
    try:
        for cmd in (["git", "add", str(OUT)], ["git", "commit", "-q", "-m", msg, "--", str(OUT)],
                    ["git", "pull", "-q", "--rebase", "--autostash"], ["git", "push", "-q"]):
            subprocess.run(cmd, cwd=OUT, check=False, timeout=300, capture_output=True)
        print(f"[git] pushed: {msg}", flush=True)
    except Exception as e:  # never stop the benchmark because of git
        print(f"[git] push skipped: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ETTh1,ETTh2,ETTm1,ETTm2,Weather,Exchange,ILI,Electricity,Traffic")
    ap.add_argument("--horizons", default="")
    ap.add_argument("--models", default="naive,dlinear,farm")
    ap.add_argument("--seeds", default="0")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", 4)))
    OUT.mkdir(parents=True, exist_ok=True)
    res_file = OUT / "results.csv"
    done = pd.read_csv(res_file) if res_file.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for ds in a.datasets.split(","):
        L = 104 if ds == "ILI" else 336
        hs = a.horizons or ("24,36,48,60" if ds == "ILI" else "96,192,336,720")
        for H in map(int, hs.split(",")):
            data = splits(ds, L, H)
            print(f"{ds} L={L} H={H}: windows train {data[0].n}, val {data[1].n}, test {data[2].n} ({DEVICE})",
                  flush=True)
            for model in a.models.split(","):
                for seed in map(int, a.seeds.split(",")):
                    key = dict(dataset=ds, lookback=L, horizon=H, model=model, seed=seed)
                    if len(done) and ((done[list(key)] == pd.Series(key)).all(axis=1)).any():
                        continue
                    r = run_model(model, L, H, data, seed, ds)
                    rows.append({**key, **r})
                    print(f"  {model:12s} seed {seed}: MSE {r['MSE']:.4f}  MAE {r['MAE']:.4f}  ({r['seconds']:.0f} s)",
                          flush=True)
                    pd.DataFrame(rows).to_csv(res_file, index=False)
        git_push(f"benchmark results: {ds} done")
    df = pd.DataFrame(rows)
    summ = df.groupby(["dataset", "horizon", "model"])[["MSE", "MAE"]].agg(["mean", "std"]).round(4)
    (OUT / "summary.md").write_text(summ.to_markdown(), encoding="utf-8")
    print(summ.to_string())
    git_push("benchmark results: run finished")


if __name__ == "__main__":
    main()
