"""FARM: Frequency-Adaptive Recursive Mixture for multi-scale time-series forecasting."""

from .forecaster import farm_available, farm_forecast, load_checkpoint, save_checkpoint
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

__version__ = "0.3.0"

__all__ = [
    "FARMTS",
    "FARMTSConfig",
    "SpectralProjector",
    "diagnostics",
    "dyadic_band_edges",
    "farm_available",
    "farm_forecast",
    "fit",
    "load_checkpoint",
    "make_windows",
    "predict",
    "save_checkpoint",
]
