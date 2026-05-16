"""
farm.model
==========
FARM (Frequency-Adaptive Recursive Mixture): trainable model for multi-step
time-series forecasting (PyTorch).

Replaces the untrained numpy reference of the first version
(archive/v1_models/farm_core.py). Same four stages, redesigned so that every
stage is differentiable and does what its name says:

Stage 1  Spectral projector
         rFFT of the input window, split into K dyadic frequency bands, inverse
         rFFT per band. The K band signals sum exactly to the input and are
         mutually orthogonal (Parseval), so no orthogonality penalty is needed.

Stage 2  Fractal (self-similar) sub-learners
         One sub-learner per band. Depth d applies the SAME residual block d
         times (weight-tied recursion), and every depth has a forecast head.

Stage 2b Cross-channel resonance (optional, channel_mix > 0)
         For multivariate input (B, C, L), the band embeddings of the C channels
         exchange information through one multi-head attention step inside each
         band, before the recursion: channels that move together in a band can
         inform each other, while the bands stay separate.

Stage 3  Adaptive depth gate
         Per sample and per band, a softmax over depths pi_{k,d}(x). The band
         forecast is the pi-weighted mixture of the depth forecasts. A ponder
         cost on the expected depth E_k[d] keeps the model shallow unless the
         input needs more computation (cf. Graves 2016, Adaptive Computation
         Time). E_k[d] is reported per sample and can be used as an anomaly /
         early-warning indicator.

Stage 4  Harmonic resonance aggregator
         rho_k = cosine similarity between the band's magnitude spectrum and a
         learned spectral template for that band. Gate w_k = sigmoid(a_k rho_k
         + b_k) switches each band's forecast on or off. Final forecast:
             y_hat = linear_skip(x) + sum_k w_k * y_hat_k

Input windows are normalised per window (mean / std) and forecasts are
de-normalised, so the output is not bounded the way a tanh output is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FARMTSConfig:
    lookback: int = 96          # L: input window length
    horizon: int = 30           # H: forecast length
    n_bands: int = 4            # K: spectral bands (1 = no spectral split)
    d_model: int = 64           # hidden size of each sub-learner
    max_depth: int = 4          # D: maximum recursion depth
    use_gate: bool = True       # False -> always use max_depth
    use_resonance: bool = True  # False -> all band gates fixed at 1
    ponder_cost: float = 1e-3   # weight of the expected-depth penalty
    dropout: float = 0.1
    min_scale: float = 0.0     # floor of the window std, in signal units (e.g. 1.0 mbar);
                               # stops near-constant windows from exploding after normalisation
    loss: str = "huber"         # "huber" (robust, default) or "mse" (when the benchmark is scored by MSE)
    patch_len: int = 0          # > 0: each band is cut into patches and processed as a sequence of patch tokens
    patch_stride: int = 8
    anchor: str = "mean"        # level the window is normalised around: "mean", "last" (random-walk-like series)
                                # or "learn" (a learned mix  a*mean + (1-a)*last,  a = sigmoid(theta))
    freq_loss: float = 0.0      # weight of the spectral loss  mean |rFFT(y_hat) - rFFT(y)|  added to the time loss
    channel_mix: int = 0        # > 0: attention heads of the cross-channel resonance step (needs (B, C, L) input)


def dyadic_band_edges(n_freq: int, n_bands: int) -> list[int]:
    """Edges of K dyadic bands over rFFT bins [0, n_freq). Lowest band holds DC."""
    if n_bands == 1:
        return [0, n_freq]
    edges = [0]
    for i in range(1, n_bands):
        edges.append(int(round(n_freq / 2 ** (n_bands - i))))
    edges.append(n_freq)
    for i in range(1, len(edges)):  # keep strictly increasing for short windows
        edges[i] = max(edges[i], edges[i - 1] + 1)
    if edges[-1] > n_freq:
        raise ValueError(f"lookback too short for {n_bands} bands")
    return edges


class SpectralProjector(nn.Module):
    """Stage 1: exact, orthogonal decomposition of the window into K bands."""

    def __init__(self, lookback: int, n_bands: int):
        super().__init__()
        self.lookback = lookback
        n_freq = lookback // 2 + 1
        self.edges = dyadic_band_edges(n_freq, n_bands)
        masks = torch.zeros(n_bands, n_freq)
        for k in range(n_bands):
            masks[k, self.edges[k] : self.edges[k + 1]] = 1.0
        self.register_buffer("masks", masks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L) -> bands (B, K, L), magnitude spectrum per band (B, K, n_freq)
        spec = torch.fft.rfft(x, dim=-1)                       # (B, n_freq)
        band_spec = spec.unsqueeze(1) * self.masks             # (B, K, n_freq)
        bands = torch.fft.irfft(band_spec, n=self.lookback, dim=-1)
        return bands, band_spec.abs()


class FractalSubLearner(nn.Module):
    """Stage 2 + 3 for one band: weight-tied recursion with a depth gate.

    patch_len = 0: the band is encoded as one vector. patch_len > 0: the band is cut into overlapping patches,
    each patch becomes a token, and the recursive block mixes features within tokens and across tokens
    (token mixing as in MLP-Mixer); the same block is still reused at every depth."""

    def __init__(self, cfg: FARMTSConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.patched = cfg.patch_len > 0
        if self.patched:
            self.n_tok = (cfg.lookback - cfg.patch_len) // cfg.patch_stride + 1
            self.encode = nn.Linear(cfg.patch_len, d)
            self.pos = nn.Parameter(torch.zeros(self.n_tok, d))
            self.token_mix = nn.Sequential(nn.LayerNorm(d), _Transpose(), nn.Linear(self.n_tok, self.n_tok),
                                           nn.GELU(), nn.Dropout(cfg.dropout), _Transpose())
            self.head = nn.Sequential(nn.Flatten(1), nn.Linear(self.n_tok * d, cfg.horizon))
        else:
            self.encode = nn.Linear(cfg.lookback, d)
            self.head = nn.Linear(d, cfg.horizon)  # shared across depths
        self.block = nn.Sequential(  # the self-similar unit, reused at every depth
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.gate = nn.Linear(d, cfg.max_depth)
        if cfg.channel_mix > 0:
            if self.patched:
                raise ValueError("channel_mix is not available together with patch tokens")
            self.mix_norm = nn.LayerNorm(d)
            self.mix = nn.MultiheadAttention(d, cfg.channel_mix, dropout=cfg.dropout, batch_first=True)

    def cross_channel(self, h: torch.Tensor, n_ch: int) -> torch.Tensor:
        """Stage 2b: attention across the C channels of one band; h is (B*C, d)."""
        hc = h.view(-1, n_ch, h.shape[-1])
        q = self.mix_norm(hc)
        return (hc + self.mix(q, q, q, need_weights=False)[0]).reshape(h.shape)

    def embed(self, band: torch.Tensor) -> torch.Tensor:
        if not self.patched:
            return self.encode(band)
        tok = band.unfold(-1, self.cfg.patch_len, self.cfg.patch_stride)   # (B, N, P)
        return self.encode(tok) + self.pos

    def step(self, h: torch.Tensor) -> torch.Tensor:
        if self.patched:
            h = h + self.token_mix(h)
        return h + self.block(h)

    def forward(self, band: torch.Tensor, n_ch: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = self.embed(band)
        if self.cfg.channel_mix > 0 and n_ch > 0:
            h0 = self.cross_channel(h0, n_ch)
        h = h0
        depth_forecasts = []
        for _ in range(self.cfg.max_depth):
            h = self.step(h)
            depth_forecasts.append(self.head(h))
        y_d = torch.stack(depth_forecasts, dim=1)            # (B, D, H)

        depths = torch.arange(1, self.cfg.max_depth + 1, device=band.device, dtype=band.dtype)
        if self.cfg.use_gate:
            g_in = h0.mean(dim=1) if self.patched else h0
            pi = F.softmax(self.gate(g_in), dim=-1)          # (B, D)
            y = (pi.unsqueeze(-1) * y_d).sum(dim=1)
            expected_depth = (pi * depths).sum(dim=-1)
        else:
            y = y_d[:, -1]
            expected_depth = torch.full_like(y[:, 0], float(self.cfg.max_depth))
        return y, expected_depth                              # (B, H), (B,)


class _Transpose(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


class FARMTS(nn.Module):
    def __init__(self, cfg: FARMTSConfig):
        super().__init__()
        self.cfg = cfg
        self.projector = SpectralProjector(cfg.lookback, cfg.n_bands)
        self.sublearners = nn.ModuleList(FractalSubLearner(cfg) for _ in range(cfg.n_bands))
        n_freq = cfg.lookback // 2 + 1
        self.templates = nn.Parameter(torch.randn(cfg.n_bands, n_freq) * 0.1)
        self.res_scale = nn.Parameter(torch.ones(cfg.n_bands))
        self.res_bias = nn.Parameter(torch.full((cfg.n_bands,), 2.0))  # bands start "on"
        self.skip = nn.Linear(cfg.lookback, cfg.horizon)
        if cfg.anchor == "learn":
            self.anchor_logit = nn.Parameter(torch.zeros(1))

    def level(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.anchor == "last":
            return x[:, -1:]
        if self.cfg.anchor == "learn":
            a = torch.sigmoid(self.anchor_logit)
            return a * x.mean(dim=-1, keepdim=True) + (1 - a) * x[:, -1:]
        return x.mean(dim=-1, keepdim=True)

    @property
    def multivariate(self) -> bool:
        """True when the model needs all channels of a window together, as (B, C, L)."""
        return self.cfg.channel_mix > 0

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, L), or (B, C, L) for multivariate input (channels share the weights)
        n_ch = 0
        if x.dim() == 3:
            B, n_ch, L = x.shape
            out = self._forward(x.reshape(B * n_ch, L), n_ch)
            for k in ("forecast", "forecast_norm", "mu", "sd"):
                out[k] = out[k].reshape(B, n_ch, -1)
            return out
        return self._forward(x, 0)

    def _forward(self, x: torch.Tensor, n_ch: int) -> dict[str, torch.Tensor]:
        # Per-window normalisation (de-normalised at the end)
        mu = self.level(x)
        sd = x.std(dim=-1, keepdim=True).clamp_min(self.cfg.min_scale) + 1e-5
        xn = (x - mu) / sd

        bands, mag = self.projector(xn)                       # Stage 1

        band_forecasts, band_depths = [], []
        for k, learner in enumerate(self.sublearners):        # Stages 2-3
            y_k, e_k = learner(bands[:, k], n_ch)
            band_forecasts.append(y_k)
            band_depths.append(e_k)
        y_bands = torch.stack(band_forecasts, dim=1)          # (B, K, H)
        exp_depth = torch.stack(band_depths, dim=1)           # (B, K)

        if self.cfg.use_resonance:                            # Stage 4
            tmpl = self.templates * self.projector.masks      # template lives in its band
            rho = F.cosine_similarity(mag, tmpl.unsqueeze(0), dim=-1, eps=1e-8)  # (B, K)
            w = torch.sigmoid(self.res_scale * rho + self.res_bias)
        else:
            rho = torch.zeros_like(exp_depth)
            w = torch.ones_like(exp_depth)

        yn = self.skip(xn) + (w.unsqueeze(-1) * y_bands).sum(dim=1)
        return {
            "forecast": yn * sd + mu,
            "forecast_norm": yn,
            "expected_depth": exp_depth,
            "band_weights": w,
            "resonance": rho,
            "mu": mu,
            "sd": sd,
        }

    def loss(self, out: dict[str, torch.Tensor], y: torch.Tensor) -> torch.Tensor:
        yn = (y - out["mu"]) / out["sd"]
        if self.cfg.loss == "mse":
            task = F.mse_loss(out["forecast_norm"], yn)
        else:
            task = F.smooth_l1_loss(out["forecast_norm"], yn)
        if self.cfg.freq_loss > 0:  # match the forecast spectrum as well (orthonormal FFT keeps the scale of the time loss)
            fp = torch.fft.rfft(out["forecast_norm"], dim=-1, norm="ortho")
            fy = torch.fft.rfft(yn, dim=-1, norm="ortho")
            task = task + self.cfg.freq_loss * (fp - fy).abs().mean()
        return task + self.cfg.ponder_cost * out["expected_depth"].mean()


def make_windows(series: np.ndarray, lookback: int, horizon: int, stride: int = 1):
    """Slice one 1-D series into (X, Y) windows."""
    X, Y = [], []
    for t in range(lookback, len(series) - horizon + 1, stride):
        X.append(series[t - lookback : t])
        Y.append(series[t : t + horizon])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def fit(
    model: FARMTS,
    X: np.ndarray,
    Y: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 2e-3,
    patience: int = 6,
    seed: int = 0,
    verbose: bool = False,
) -> FARMTS:
    """Adam + early stopping on validation MAE. Restores the best weights."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch_size):
            idx = perm[i : i + batch_size]
            out = model(Xt[idx])
            loss = model.loss(out, Yt[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val_mae = float(np.mean(np.abs(predict(model, X_val) - Y_val)))
        if verbose:
            print(f"  epoch {epoch + 1:3d}  val MAE {val_mae:.4f}")
        if val_mae < best - 1e-6:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model: FARMTS, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        outs.append(model(torch.from_numpy(X[i : i + batch_size]))["forecast"].numpy())
    return np.concatenate(outs)


@torch.no_grad()
def diagnostics(model: FARMTS, X: np.ndarray) -> dict[str, np.ndarray]:
    """Expected depth and band weights per window (for interpretation / early warning)."""
    model.eval()
    out = model(torch.from_numpy(X))
    return {k: out[k].numpy() for k in ("expected_depth", "band_weights", "resonance")}
