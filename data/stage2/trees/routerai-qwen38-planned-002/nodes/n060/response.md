

```python
"""Fix ordinal bug by replacing .toordinal() with native pandas Timedelta subtraction.
All date arithmetic uses (Timestamp - Timestamp).days which returns integer day counts
without requiring an ordinal conversion. The modeling logic (52-week seasonal anchor,
gap-dependent persistence blend, optional trend adjustment) is preserved unchanged.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_ts = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)

    last_obs_ts = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_ts - last_obs_ts).days

    anchor_ts = target_ts - pd.Timedelta(days=364)
    diffs = (history["date"] - anchor_ts).abs().dt.days
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].iloc[idx])
    anchor_dist_days = int(diffs.iloc[idx])

    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    twelve_weeks_ago_ts = last_obs_ts - pd.Timedelta(days=84)
    recent_count = int((history["date"] >= twelve_weeks_ago_ts).sum())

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