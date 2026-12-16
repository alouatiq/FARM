# FARM compared with other forecasters

| Model | How the window is decomposed | Channels | Computation per window | What it reports |
|---|---|---|---|---|
| DLinear | moving-average trend + remainder, one linear map each | independent | fixed | forecast |
| PatchTST | patches of the window, Transformer over patches | independent | fixed | forecast |
| iTransformer | one token per channel, attention across channels | mixed | fixed | forecast |
| TimeMixer | several down-sampled scales, MLP mixing | independent | fixed | forecast |
| **FARM** | exact FFT bands that sum to the window | independent, optional attention | adaptive depth per band (optional) | forecast, 95 % interval, band weights, depth |

Where FARM helps: series with clear cycles on several scales (ETT, Weather, Traffic, Electricity), where the
linear path catches the bulk and the band networks correct what is left.

Where it does not: series close to a random walk (Exchange), where no model beats the last value, and very
short histories, where a linear model with normalisation is almost as good and cheaper. See
[Benchmarks](../benchmarks.md).
