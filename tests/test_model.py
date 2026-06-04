"""Tests for farm.model: decomposition properties, shapes, ablations, learning."""

import numpy as np
import pytest
import torch

from farm import FARMTS, FARMTSConfig, SpectralProjector, dyadic_band_edges, fit, make_windows, predict


@pytest.mark.parametrize("n_freq,n_bands", [(49, 4), (49, 1), (17, 3), (65, 5)])
def test_band_edges_partition_the_spectrum(n_freq, n_bands):
    edges = dyadic_band_edges(n_freq, n_bands)
    assert edges[0] == 0 and edges[-1] == n_freq
    assert len(edges) == n_bands + 1
    assert all(b > a for a, b in zip(edges, edges[1:]))


@pytest.mark.parametrize("lookback,n_bands", [(96, 4), (64, 3), (33, 2)])
def test_bands_sum_to_input_and_are_orthogonal(lookback, n_bands):
    torch.manual_seed(0)
    x = torch.randn(32, lookback)
    bands, _ = SpectralProjector(lookback, n_bands)(x)
    assert torch.allclose(bands.sum(dim=1), x, atol=1e-4)
    gram = torch.einsum("bkl,bjl->kj", bands, bands) / len(x)
    off_diagonal = gram - torch.diag(torch.diag(gram))
    assert off_diagonal.abs().max() < 1e-3


def test_forward_shapes_and_ranges():
    cfg = FARMTSConfig(lookback=48, horizon=12, n_bands=3, d_model=16, max_depth=4)
    out = FARMTS(cfg)(torch.randn(8, 48))
    assert out["forecast"].shape == (8, 12)
    assert out["expected_depth"].shape == (8, 3)
    assert out["band_weights"].shape == (8, 3)
    assert torch.isfinite(out["forecast"]).all()
    assert (out["expected_depth"] >= 1).all() and (out["expected_depth"] <= 4).all()
    assert (out["band_weights"] > 0).all() and (out["band_weights"] < 1).all()


def test_forecast_follows_shift_and_scale_of_the_input():
    """Per-window normalisation: forecasting a*x+b gives a*f(x)+b (a > 0).
    So the output is not bounded, unlike the tanh output of the first version."""
    torch.manual_seed(0)
    model = FARMTS(FARMTSConfig(lookback=48, horizon=12, d_model=16)).eval()
    x = torch.randn(4, 48)
    with torch.no_grad():
        base = model(x)["forecast"]
        moved = model(10.0 * x + 1000.0)["forecast"]
    assert torch.allclose(moved, 10.0 * base + 1000.0, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("change", [{"n_bands": 1}, {"use_gate": False}, {"use_resonance": False}])
def test_ablation_variants_run(change):
    cfg = FARMTSConfig(lookback=48, horizon=12, d_model=16, max_depth=3, **change)
    out = FARMTS(cfg)(torch.randn(4, 48))
    assert out["forecast"].shape == (4, 12)
    if change.get("use_gate") is False:
        assert torch.allclose(out["expected_depth"], torch.full_like(out["expected_depth"], 3.0))
    if change.get("use_resonance") is False:
        assert torch.allclose(out["band_weights"], torch.ones_like(out["band_weights"]))


def test_make_windows_shapes():
    X, Y = make_windows(np.arange(100, dtype=np.float32), lookback=20, horizon=5, stride=1)
    assert X.shape == (76, 20) and Y.shape == (76, 5)
    assert X[0, -1] == 19 and Y[0, 0] == 20


def test_training_beats_last_value_on_a_noisy_sine():
    rng = np.random.default_rng(0)
    t = np.arange(3000)
    series = (np.sin(2 * np.pi * t / 20) + 0.1 * rng.normal(size=t.size)).astype(np.float32)
    X, Y = make_windows(series, lookback=48, horizon=12, stride=2)
    n = len(X)
    Xtr, Ytr = X[: int(0.7 * n)], Y[: int(0.7 * n)]
    Xva, Yva = X[int(0.7 * n) : int(0.85 * n)], Y[int(0.7 * n) : int(0.85 * n)]
    Xte, Yte = X[int(0.85 * n) :], Y[int(0.85 * n) :]
    model = fit(FARMTS(FARMTSConfig(lookback=48, horizon=12, d_model=32, max_depth=2)),
                Xtr, Ytr, Xva, Yva, epochs=8, seed=0)
    mae_farm = np.abs(predict(model, Xte) - Yte).mean()
    mae_naive = np.abs(np.repeat(Xte[:, -1:], 12, axis=1) - Yte).mean()
    assert mae_farm < 0.5 * mae_naive
