

```python
"""Epoch-based integer day arithmetic for influenza hospital admissions forecasting.
Fixes the parent's AttributeError on Timestamp.days by converting all timestamps to
int64 nanoseconds since Unix epoch and dividing by NS_PER_DAY to obtain integer day
offsets. The model uses a 52-week seasonal anchor (target_day - 364) with a
gap-dependent persistence blend: as the gap between the last observation and the
target date grows, the forecast shifts from the most recent value toward the
same-week-last-year value. A simple trend adjustment is applied when recent
momentum is significant. All date comparisons use integer day offsets, avoiding
any Timedelta or .days attribute access.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

NS_PER_DAY = 86400000000000


def forecast(history, task):
    target_day = int(pd.Timestamp(task["target_end_date"]).value) // NS_PER_DAY

    history = history.sort_values("date").reset_index(drop=True)
    history["day"] = history["date"].values.astype(np.int64) // NS_PER_DAY

    last_obs_day = int(history["day"].iloc[-1])
    last_obs_val = float(history["admissions"].iloc[-1])

    gap_days = target_day - last_obs_day

    anchor_day = target_day - 364
    diffs = (history["day"] - anchor_day).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = int(diffs.loc[idx])

    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    twelve_weeks_ago_day = last_obs_day - 84
    recent_count = int((history["day"] >= twelve_weeks_ago_day).sum())

    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())

        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    forecast_val = max(0.0, forecast_val)
    return float(forecast_val)


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```