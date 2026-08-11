"""Tests for farm.forecaster: the three modes, checkpoints, band and diagnostics log."""

import csv

import numpy as np
import pytest

from farm import FARMTS, FARMTSConfig, farm_forecast, fit, make_windows, save_checkpoint


def _series(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (20 + np.sin(2 * np.pi * t / 25) + 0.1 * rng.normal(size=n)).tolist()


def _check_result(r, horizon):
    assert len(r["forecast"]) == len(r["lower_95"]) == len(r["upper_95"]) == horizon
    assert all(lo <= f <= up for lo, f, up in zip(r["lower_95"], r["forecast"], r["upper_95"]))


def test_short_history_uses_fallback():
    r = farm_forecast([1.0, 2.0, 3.0], horizon=5)
    assert r["mode"] == "fallback"
    _check_result(r, 5)


def test_non_finite_values_are_ignored():
    values = _series(60)
    values[10] = float("nan")
    values[20] = float("inf")
    r = farm_forecast(values, horizon=5)
    assert all(np.isfinite(r["forecast"]))


def test_per_request_mode(monkeypatch):
    monkeypatch.delenv("FARM_CHECKPOINT", raising=False)
    r = farm_forecast(_series(400), horizon=10)
    assert r["mode"] == "per_request"
    _check_result(r, 10)
    assert r["rmse_val"] is not None
    assert len(r["diagnostics"]["expected_depth"]) == len(r["diagnostics"]["band_weights"])
    assert abs(r["forecast"][0] - 20) < 3  # stays at the level of the signal


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    series = np.asarray(_series(2000, seed=1), dtype=np.float32)
    X, Y = make_windows(series, lookback=48, horizon=20, stride=2)
    split = int(0.8 * len(X))
    model = fit(FARMTS(FARMTSConfig(lookback=48, horizon=20, d_model=16, max_depth=2)),
                X[:split], Y[:split], X[split:], Y[split:], epochs=3)
    path = tmp_path_factory.mktemp("ckpt") / "farm_test.pt"
    save_checkpoint(model, X[split:], Y[split:], path, note="unit test")
    return path


def test_pretrained_mode(checkpoint):
    r = farm_forecast(_series(100), horizon=15, checkpoint=checkpoint)
    assert r["mode"] == "pretrained"
    _check_result(r, 15)


def test_pretrained_pads_short_history(checkpoint):
    r = farm_forecast(_series(20), horizon=5, checkpoint=checkpoint)
    assert r["mode"] == "pretrained"
    _check_result(r, 5)


def test_horizon_longer_than_checkpoint_falls_back_to_training(checkpoint, monkeypatch):
    monkeypatch.delenv("FARM_CHECKPOINT", raising=False)
    r = farm_forecast(_series(400), horizon=25, checkpoint=checkpoint)
    assert r["mode"] == "per_request"


def test_checkpoint_from_environment(checkpoint, monkeypatch):
    monkeypatch.setenv("FARM_CHECKPOINT", str(checkpoint))
    assert farm_forecast(_series(100), horizon=5)["mode"] == "pretrained"


def test_diagnostics_log(checkpoint, tmp_path, monkeypatch):
    log = tmp_path / "diag.csv"
    monkeypatch.setenv("FARM_DIAG_LOG", str(log))
    farm_forecast(_series(100), horizon=5, checkpoint=checkpoint, context={"sensor": "V01"})
    rows = list(csv.DictReader(log.open()))
    assert rows[0]["mode"] == "pretrained" and rows[0]["ctx_sensor"] == "V01"
    assert "depth_band1" in rows[0] and "weight_band1" in rows[0]
