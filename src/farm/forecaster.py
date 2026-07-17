"""
Platform-neutral FARM forecaster: one call in, forecast with a 95 % band out.

    from farm import farm_forecast
    result = farm_forecast(values, horizon=30)                     # trains on `values`
    result = farm_forecast(values, horizon=30, checkpoint="m.pt")  # uses a trained model

Three modes, chosen automatically:

1. Pretrained (recommended): a checkpoint from `save_checkpoint` (argument
   `checkpoint`, or the FARM_CHECKPOINT environment variable). Fast, trained on
   many historical series.
2. Per-request: a small FARM is trained on the given history itself.
   Slower, and needs enough history (at least 40 training windows).
3. Fallback: last value + recent slope, for very short histories.
   The result says which mode was used.

95 % band: y_hat_h ± 1.96 · sigma_h, where sigma_h is the standard deviation of
held-out forecast errors at step h, not a sqrt(h) assumption.

Optional diagnostics log: FARM_DIAG_LOG=/path/farm_diag.csv appends one row per
forecast with the expected depth per band and the band weights.
"""

from __future__ import annotations

import csv
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .model import FARMTS, FARMTSConfig, fit, make_windows, predict

_Z95 = 1.96
_cache: dict[str, tuple[FARMTS, dict]] = {}
_lock = threading.Lock()


def farm_available() -> bool:
    """True when torch is importable (FARM's only heavy dependency)."""
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


# ── Checkpoints ──────────────────────────────────────────────────────────────


def save_checkpoint(
    model: FARMTS,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    path: str | Path,
    **metadata,
) -> dict:
    """Save a trained model with the per-step residual spread used for the 95 % band.

    The spread is stored in units of the window standard deviation, so the band
    scales with the level of variability of each new window.
    """
    sd = np.maximum(X_val.std(axis=1, keepdims=True), model.cfg.min_scale) + 1e-5
    resid_norm = (predict(model, X_val) - Y_val) / sd
    ckpt = {
        "config": dict(model.cfg.__dict__),
        "state_dict": model.state_dict(),
        "residual_sd_norm": resid_norm.std(axis=0, ddof=1).tolist(),
        "val_rmse_norm": float(np.sqrt(np.mean(resid_norm**2))),
        **metadata,
    }
    torch.save(ckpt, path)
    return ckpt


def load_checkpoint(path: str | Path) -> tuple[FARMTS, dict]:
    """Load (and cache) a checkpoint written by `save_checkpoint`."""
    key = str(Path(path).resolve())
    if key not in _cache:
        with _lock:
            if key not in _cache:
                ckpt = torch.load(key, map_location="cpu", weights_only=False)
                model = FARMTS(FARMTSConfig(**ckpt["config"]))
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                _cache[key] = (model, ckpt)
    return _cache[key]


# ── Helpers ──────────────────────────────────────────────────────────────────


def _band(preds: np.ndarray, sigma: np.ndarray) -> tuple[list[float], list[float]]:
    half = _Z95 * sigma
    return [round(float(v), 3) for v in preds - half], [round(float(v), 3) for v in preds + half]


def _pad_left(arr: np.ndarray, length: int) -> np.ndarray:
    if arr.size >= length:
        return arr[-length:]
    return np.concatenate([np.full(length - arr.size, arr[0]), arr])


@torch.no_grad()
def _run(model: FARMTS, window: np.ndarray) -> dict:
    model.eval()
    out = model(torch.from_numpy(window.astype(np.float32))[None])
    return {
        "forecast": out["forecast"][0].numpy(),
        "sd": float(out["sd"][0, 0]),
        "expected_depth": out["expected_depth"][0].numpy(),
        "band_weights": out["band_weights"][0].numpy(),
    }


def _log(mode: str, n: int, horizon: int, res: dict, context: dict | None) -> None:
    log_path = os.getenv("FARM_DIAG_LOG", "")
    if not log_path:
        return
    path = Path(log_path)
    new = not path.exists()
    row = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "n_history": n,
        "horizon": horizon,
        **{f"ctx_{k}": v for k, v in (context or {}).items()},
        **{f"depth_band{k + 1}": round(float(v), 4) for k, v in enumerate(res["expected_depth"])},
        **{f"weight_band{k + 1}": round(float(v), 4) for k, v in enumerate(res["band_weights"])},
    }
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _diagnostics(res: dict) -> dict:
    return {
        "expected_depth": [round(float(v), 4) for v in res["expected_depth"]],
        "band_weights": [round(float(v), 4) for v in res["band_weights"]],
    }


def _fallback(arr: np.ndarray, horizon: int) -> dict:
    tail = arr[-max(2, arr.size // 10):]
    slope = (tail[-1] - tail[0]) / max(1, len(tail) - 1)
    sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.5
    preds = arr[-1] + slope * np.arange(1, horizon + 1)
    lower, upper = _band(preds, sigma * np.sqrt(np.arange(1, horizon + 1)))
    return {"forecast": [round(float(v), 3) for v in preds], "lower_95": lower,
            "upper_95": upper, "rmse_val": None, "mode": "fallback", "diagnostics": None}


# ── Public entry point ───────────────────────────────────────────────────────


def farm_forecast(
    values: list[float],
    horizon: int,
    context: dict | None = None,
    checkpoint: str | Path | None = None,
) -> dict:
    """Forecast the next `horizon` points after `values`.

    Returns a dict with `forecast`, `lower_95`, `upper_95` (lists of length
    `horizon`), `rmse_val` (held-out RMSE or None), `mode` ("pretrained",
    "per_request" or "fallback") and `diagnostics` (expected depth and band
    weights per band, or None). `context` is only written to the diagnostics log.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 8:
        return _fallback(arr if arr.size else np.zeros(1), horizon)

    # ── Mode 1: pretrained model ─────────────────────────────────────────────
    ckpt_path = checkpoint or os.getenv("FARM_CHECKPOINT", "")
    if ckpt_path and Path(ckpt_path).is_file():
        model, meta = load_checkpoint(ckpt_path)
        if horizon <= model.cfg.horizon:
            res = _run(model, _pad_left(arr, model.cfg.lookback))
            preds = res["forecast"][:horizon]
            sigma = np.asarray(meta["residual_sd_norm"][:horizon]) * res["sd"]
            lower, upper = _band(preds, sigma)
            _log("pretrained", arr.size, horizon, res, context)
            return {"forecast": [round(float(v), 3) for v in preds], "lower_95": lower,
                    "upper_95": upper, "rmse_val": meta.get("val_rmse_norm"), "mode": "pretrained",
                    "diagnostics": _diagnostics(res)}

    # ── Mode 2: train on the given history ───────────────────────────────────
    lookback = int(min(96, max(16, arr.size // 4)))
    X, Y = make_windows(arr.astype(np.float32), lookback, horizon)
    if len(X) < 40:
        return _fallback(arr, horizon)
    n_val = max(8, len(X) // 6)
    # Validation = most recent windows, so the band reflects current behaviour
    Xtr, Ytr, Xva, Yva = X[:-n_val], Y[:-n_val], X[-n_val:], Y[-n_val:]
    cfg = FARMTSConfig(lookback=lookback, horizon=horizon, d_model=32, max_depth=3,
                       n_bands=3 if lookback >= 32 else 2)
    torch.manual_seed(0)
    model_req = fit(FARMTS(cfg), Xtr, Ytr, Xva, Yva, epochs=15, batch_size=64, patience=4)
    resid = predict(model_req, Xva) - Yva
    sigma = resid.std(axis=0, ddof=1)
    rmse = float(math.sqrt(np.mean(resid**2)))
    res = _run(model_req, arr[-lookback:])
    lower, upper = _band(res["forecast"], sigma)
    _log("per_request", arr.size, horizon, res, context)
    return {"forecast": [round(float(v), 3) for v in res["forecast"]], "lower_95": lower,
            "upper_95": upper, "rmse_val": round(rmse, 4), "mode": "per_request",
            "diagnostics": _diagnostics(res)}
