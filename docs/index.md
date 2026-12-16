# FARM

Frequency-Adaptive Recursive Mixture: a forecasting model for signals with several time scales.

FARM splits each input window into frequency bands that sum back to the window, forecasts every band with a
small network that reuses one block several times, and adds the band forecasts to a linear forecast. Every
forecast comes with a 95 % interval, the weight of each band and the depth the network used.

| Start here | |
|---|---|
| [Quick start](tutorials/01_quickstart.md) | a first forecast in five lines |
| [Your own data](tutorials/02_your_own_data.md) | train, validate, save and reuse a model |
| [Bands and depth](tutorials/03_bands_and_depth.md) | what the diagnostics mean |
| [Early warning](tutorials/04_early_warning.md) | alarms from the forecast interval |
| [Mathematical formulation](theory/formulation.md) | the model in equations |
| [Comparison](theory/comparison.md) | how FARM differs from other forecasters |
| [Benchmarks](benchmarks.md) | protocol and results on nine public datasets |
| [API reference](api.md) | every public function |
