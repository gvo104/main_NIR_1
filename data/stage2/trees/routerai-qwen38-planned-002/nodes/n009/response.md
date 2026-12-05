

```python
"""Multiplicative seasonal ratio on recent exponential level.

Hypothesis: A multiplicative seasonal index computed from the ratio of the
52-week-ago value to the 104-week-ago value, applied to a short exponential
moving average of recent observations, will outperform the parent Fourier
blend by preserving the dominant recent-level signal while adding a local,
data-driven seasonal correction that adapts to the actual seasonal shift
rather than imposing a global Fourier shape.

Implementation: Base level is EWM (span=4) of the last 8 observations.
Seasonal ratio = v52/v104 clipped to [0.4, 2.5], where v52 and v104 are
observations nearest to target_end - 364d and target_end - 728d respectively.
Reduces to pure persistence when v104 is unavailable or ratio is near 1.0.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n == 1:
        return max(0.0, float(values[0]))

    # Base level: EWM of last min(8, n) observations with span=4 (alpha=2/5)
    window = min(8, n)
    recent = pd.Series(values[-window:])
    base_level = float(recent.ewm(span=4, adjust=False).mean().iloc[-1])

    if base_level <= 0:
        return 0.0

    # Find v52: observation closest to target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))

    if diffs_52[idx_52] > 21:
        seasonal_ratio = 1.0
    else:
        v52 = float(values[idx_52])

        # Find v104: observation closest to target_end - 728 days
        target_104 = target_end - pd.Timedelta(days=728)
        diffs_104 = np.abs((dates - target_104).days).values
        idx_104 = int(np.argmin(diffs_104))

        if diffs_104[idx_104] <= 21:
            v104 = float(values[idx_104])
            if v104 > 0:
                seasonal_ratio = v52 / v104
                seasonal_ratio = float(np.clip(seasonal_ratio, 0.4, 2.5))
            else:
                seasonal_ratio = 1.0
        else:
            seasonal_ratio = 1.0

    prediction = base_level * seasonal_ratio
    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```