# Changelog

## 0.3.0 — December 2026
- Public repository: README with figures, documentation pages, README in every folder.
- LICENSE: free for non-commercial use, commercial use with written permission; licence notice on import
  (`FARM_QUIET=1` hides it) and `farm.license()`.
- Package `farm-forecast` (wheel and source archive attached to the GitHub release).
- Figures made from the benchmark results (`assets/make_figures.py`).
- Public benchmark on 9 datasets against DLinear, PatchTST, iTransformer and TimeMixer.
- Optional cross-channel step for multivariate data; per-dataset setting chosen on validation data.
- Optional level anchor and spectral loss.
- Packaging for a stand-alone repository (`src/` layout, documentation template).
- Tests for the optional parts (scale floor, loss choice, level anchor, spectral loss, patch tokens,
  cross-channel step); benchmark results and summary; band-decomposition figure.

## 0.2.0 — October 2026
- Trainable FARM-TS in PyTorch: exact frequency-band split, weight-tied recursive learners, adaptive depth gate,
  resonance weighting; one-call forecaster with a 95 % band and diagnostics; tests.

## 0.1 — 2025–2026 (private drafts)
- Development started in September 2025 as private drafts during doctoral studies; a first untrained prototype
  followed in 2026.
