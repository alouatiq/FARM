# Early warning with the forecast interval

FARM's interval is $\hat y_h \pm 1.96\,\sigma_h$, so the forecast also gives a probability that the signal
leaves a tolerance band $[l, u]$ within the horizon:

```python
# needs SciPy: pip install scipy
import numpy as np
from scipy.stats import norm

f = np.array(result["forecast"])
s = (np.array(result["upper_95"]) - f) / 1.96                # sigma per step
p_out = 1 - (norm.cdf((u - f) / s) - norm.cdf((l - f) / s))  # probability of leaving [l, u] at each step
alarm = p_out.max() > threshold
```

Choose `threshold` on held-out data for the false-alarm rate you can accept, for example one alarm per week on
normal operation. A forecast alarm does not replace a plain tolerance check on the measured value: sudden faults
with no trace in the history cannot be predicted.
