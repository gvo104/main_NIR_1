

```python
"""Last-year-same-time lookup with gap-aware persistence blend for influenza forecasting.
Selects the single calendar-closest observation to target_end_date minus 52 weeks as the seasonal
anchor. Blends with persistence using a gap-dependent weight: small gaps favor persistence, large
gaps favor the seasonal analog. Adds a short-term trend adjustment when sufficient recent data
exists. Fix: use .days attribute on Timedelta to extract integer day count for float conversion.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])

    # Sort by date to ensure correct ordering
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])

    # Gap between last observation and target
    gap_days = (target_end - last_obs_date).days

    # Anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)

    # Find closest observation to anchor_date
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx].days)

    # Seasonal forecast: use last-year value if close enough, else persistence
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    # Gap-dependent blend weight: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 28.0)

    # Base forecast
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    # Trend adjustment: use last 4 vs preceding 4 observations
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())

    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())

        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    # Clamp to nonnegative
    forecast_val = max(0.0, forecast_val)

    return forecast_val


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