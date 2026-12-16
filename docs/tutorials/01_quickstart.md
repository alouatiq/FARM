# Quick start

```bash
git clone https://github.com/alouatiq/FARM.git && cd FARM
pip install -e .
```

```python
import numpy as np
from farm import farm_forecast

t = np.arange(1200)
values = np.sin(2 * np.pi * t / 48) + 0.002 * t + 0.1 * np.random.default_rng(0).standard_normal(1200)

result = farm_forecast(values, horizon=30)
print(result["mode"])              # "per_request": a small FARM was trained on `values`
print(result["forecast"][:5])
print(result["lower_95"][:5], result["upper_95"][:5])
print(result["diagnostics"])       # expected depth and weight of each band
```

`farm_forecast` returns plain lists, so the result can go straight into JSON or a plot. With a trained
checkpoint (`checkpoint="model.pt"`) the call is fast and skips training; see
[Your own data](02_your_own_data.md).
