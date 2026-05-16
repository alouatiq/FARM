"""FARM: Frequency-Adaptive Recursive Mixture for multi-scale time-series forecasting."""

from .model import (
    FARMTS,
    FARMTSConfig,
    SpectralProjector,
    diagnostics,
    dyadic_band_edges,
    fit,
    make_windows,
    predict,
)

__version__ = "0.1.0"

__all__ = [
    "FARMTS",
    "FARMTSConfig",
    "SpectralProjector",
    "diagnostics",
    "dyadic_band_edges",
    "fit",
    "make_windows",
    "predict",
]
