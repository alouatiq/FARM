"""Tests for the optional parts of FARM-TS added after version 0.2: scale floor, loss choice, level anchor,
spectral loss, patch tokens and the cross-channel step for multivariate input."""

import pytest
import torch

from farm import FARMTS, FARMTSConfig

L, H = 48, 12


def model(**kw):
    torch.manual_seed(0)
    return FARMTS(FARMTSConfig(lookback=L, horizon=H, n_bands=2, d_model=16, max_depth=3, **kw))


# ── scale floor ──────────────────────────────────────────────────────────────


def test_scale_floor_keeps_flat_windows_finite():
    """A constant window has zero spread; without a floor the normalisation divides by ~0."""
    m = model(min_scale=0.1).eval()
    x = torch.full((4, L), 7.0)
    with torch.no_grad():
        out = m(x)
    assert torch.isfinite(out["forecast"]).all()
    assert torch.allclose(out["sd"], torch.full_like(out["sd"], 0.1), atol=1e-4)


# ── loss choice and spectral loss ────────────────────────────────────────────


def test_mse_and_huber_losses_differ_and_train():
    x, y = torch.randn(16, L), 3.0 * torch.randn(16, H)
    for name in ("huber", "mse"):
        m = model(loss=name)
        loss = m.loss(m(x), y)
        loss.backward()
        assert torch.isfinite(loss)
    m_h, m_m = model(loss="huber"), model(loss="mse")
    assert not torch.isclose(m_h.loss(m_h(x), y), m_m.loss(m_m(x), y))


def test_spectral_loss_adds_a_positive_term():
    x, y = torch.randn(16, L), torch.randn(16, H)
    base, spec = model(freq_loss=0.0), model(freq_loss=0.5)
    spec.load_state_dict(base.state_dict())
    l0, l1 = base.loss(base(x), y), spec.loss(spec(x), y)
    assert l1 > l0
    l1.backward()


# ── level anchor ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("anchor", ["mean", "last", "learn"])
def test_anchor_keeps_shift_and_scale_equivariance(anchor):
    m = model(anchor=anchor).eval()
    x = torch.randn(4, L)
    with torch.no_grad():
        base = m(x)["forecast"]
        moved = m(5.0 * x + 100.0)["forecast"]
    assert torch.allclose(moved, 5.0 * base + 100.0, rtol=1e-3, atol=1e-2)


def test_last_anchor_uses_the_last_value_and_learned_anchor_is_trainable():
    x = torch.randn(4, L)
    out = model(anchor="last")(x)
    assert torch.allclose(out["mu"], x[:, -1:])
    m = model(anchor="learn")
    assert any(n == "anchor_logit" for n, _ in m.named_parameters())


# ── patch tokens ─────────────────────────────────────────────────────────────


def test_patch_tokens_forward_and_backward():
    m = model(patch_len=8, patch_stride=4)
    x, y = torch.randn(4, L), torch.randn(4, H)
    out = m(x)
    assert out["forecast"].shape == (4, H)
    m.loss(out, y).backward()


def test_patch_tokens_and_channel_mixing_cannot_be_combined():
    with pytest.raises(ValueError):
        model(patch_len=8, channel_mix=2)


# ── cross-channel step (multivariate input) ──────────────────────────────────


def test_multivariate_input_shapes():
    m = model(channel_mix=2)
    assert m.multivariate
    out = m(torch.randn(3, 5, L))
    assert out["forecast"].shape == (3, 5, H)
    assert out["mu"].shape == (3, 5, 1)
    m.loss(out, torch.randn(3, 5, H)).backward()


def test_channel_mixing_lets_channels_inform_each_other():
    """With the cross-channel step, changing channel 0 changes the forecast of channel 1;
    without it, channels are forecast independently."""
    x = torch.randn(2, 4, L)
    x2 = x.clone()
    x2[:, 0] += 3.0 * torch.randn(2, L)
    mixed, independent = model(channel_mix=2).eval(), model(channel_mix=0).eval()
    with torch.no_grad():
        assert not torch.allclose(mixed(x)["forecast"][:, 1], mixed(x2)["forecast"][:, 1])
        assert torch.allclose(independent(x)["forecast"][:, 1], independent(x2)["forecast"][:, 1])
