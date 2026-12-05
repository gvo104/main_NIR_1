

```python
"""Multi-point seasonal estimate with aggressive exponential gap weighting.

Averages up to 3 observations within +/-7 days of the 52-week mark to
reduce noise in the seasonal signal. Uses an exponential weight with cap
0.85 (decay constant 6 weeks) to shift more aggressively toward the
seasonal estimate at moderate gaps (4-16 weeks), where the parent's
linear weight under-weights the seasonal component.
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

    persistence = float(values[-1])

    # Gap in weeks between last observation and target
    gap_days = (target_end - dates[-1]).days
    gap_weeks = max(0.0, gap_days / 7.0)

    # Seasonal: find observations within +/-7 days of target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values

    # Try 7-day window first (captures up to 3 weekly observations)
    mask_7 = diffs_52 <= 7
    if mask_7.sum() > 0:
        seasonal = float(values[mask_7].mean())
    else:
        # Expand to 14-day window
        mask_14 = diffs_52 <= 14
        if mask_14.sum() > 0:
            seasonal = float(values[mask_14].mean())
        else:
            # Fall back to pure persistence
            return max(0.0, persistence)

    # Exponential weight with cap 0.85, decay constant 6 weeks
    seasonal_weight = 0.85 * (1.0 - np.exp(-gap_weeks / 6.0))

    forecast_val = (1.0 - seasonal_weight) * persistence + seasonal_weight * seasonal

    return max(0.0, float(forecast_val))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```