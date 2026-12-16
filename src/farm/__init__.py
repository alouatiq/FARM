"""FARM: Frequency-Adaptive Recursive Mixture for multi-scale time-series forecasting.

Copyright (c) 2025-2026 Hassan Al Ouatiq. All rights reserved. Free for research, study and evaluation;
not for commercial use without written permission (alh@dr.com). See the LICENSE file or `farm.license()`.
"""

import os
import sys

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

_NOTICE = (
    f"FARM {__version__} (c) 2025-2026 Hassan Al Ouatiq. Free for research, study and evaluation; "
    "commercial use needs written permission (alh@dr.com). Details: farm.license(). "
    "Set FARM_QUIET=1 to hide this message."
)


def license() -> str:  # noqa: A001 (same name as the builtin, on purpose: farm.license())
    """Return (and print) the licence terms of FARM."""
    text = (
        "FARM is not open-source software. Copyright (c) 2025-2026 Hassan Al Ouatiq. All rights reserved.\n"
        "Allowed without asking: installing and running FARM for research, study, teaching and evaluation, and\n"
        "reproducing the published results.\n"
        "Needs written permission: commercial use, use in a product or service, redistribution of modified or\n"
        "unmodified copies.\n"
        "Please cite FARM in scientific work (see CITATION.cff). Full text: "
        "https://github.com/alouatiq/FARM/blob/main/LICENSE\n"
        "Contact: alh@dr.com"
    )
    print(text)
    return text


if not os.environ.get("FARM_QUIET"):
    print(_NOTICE, file=sys.stderr)

__all__ = [
    "FARMTS",
    "FARMTSConfig",
    "SpectralProjector",
    "diagnostics",
    "dyadic_band_edges",
    "farm_available",
    "farm_forecast",
    "fit",
    "license",
    "load_checkpoint",
    "make_windows",
    "predict",
    "save_checkpoint",
]
