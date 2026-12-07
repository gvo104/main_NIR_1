

```python
"""Ratio-adjusted seasonal naive with gap-adaptive blending.

Extends the parent's gap-adaptive persistence/seasonal blend by scaling
the seasonal estimate by the ratio of the recent 4-week mean to the
same-period-last-year 4-week mean. This captures inter-annual magnitude
shifts in flu season intensity. The ratio is clipped to [0.5, 2.0] for
stability. The seasonal window uses the mean of observations within
±10 days (expanding to ±20) of target_end minus 364 days.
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

    # Seasonal naive: mean of observations near target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values

    # Try ±10 days first, then expand to ±20
    mask_10 = diffs_52 <= 10
    if mask_10.any():
        seasonal = float(values[mask_10].mean())
    else:
        mask_20 = diffs_52 <= 20
        if mask_20.any():
            seasonal = float(values[mask_20].mean())
        else:
            # No seasonal match found; fall back to pure persistence
            return max(0.0, persistence)

    # Ratio adjustment: recent 4-week mean / same-period-last-year mean
    recent_level = float(values[-min(4, n):].mean())

    ref_date = dates[-1] - pd.Timedelta(days=364)
    diffs_ref = np.abs((dates - ref_date).days).values
    mask_ref = diffs_ref <= 10

    if mask_ref.any():
        same_period = float(values[mask_ref].mean())
        if same_period > 0:
            ratio = float(np.clip(recent_level / same_period, 0.5, 2.0))
        else:
            ratio = 1.0
    else:
        ratio = 1.0

    adjusted_seasonal = seasonal * ratio

    # Gap-adaptive weight: increases with gap, capped at 0.80
    seasonal_weight = min(0.80, gap_weeks / 18.0)

    forecast_val = (1.0 - seasonal_weight) * persistence + seasonal_weight * adjusted_seasonal

    return max(0.0, float(forecast_val))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```