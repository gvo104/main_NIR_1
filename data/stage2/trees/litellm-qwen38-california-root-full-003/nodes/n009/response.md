

```python
"""
Holt-Winters additive seasonal exponential smoothing (period=52) for weekly
California influenza hospital admissions forecasting.

Model: Exponential smoothing with additive damped trend and additive 52-week
seasonal components. Uses statsmodels.tsa.holtwinters.ExponentialSmoothing
with initialization_method='estimated' and damped_trend=True.

Applicability:
- For histories with >= 104 rows (2 full seasons): fits Holt-Winters with
  damped trend and forecasts target_lag_weeks steps ahead.
- For histories with < 104 rows: falls back to seasonal naive (closest
  observation to target_end_date - 364 days; if none within 21 days, uses
  overall mean).

The damped trend prevents linear extrapolation bias for long-lag origins.
The seasonal component adapts to recent history and captures year-to-year
variation in the flu season shape. For long-lag cases (e.g., April data
forecasting November), the seasonal component provides the appropriate
peak adjustment while the level reflects the most recent observed state.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

    prediction = None

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend='add',
                damped_trend=True,
                seasonal='add',
                seasonal_periods=52,
                initialization_method='estimated',
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

    # Fallback: seasonal naive
    if prediction is None or not np.isfinite(prediction):
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        if date_diffs[idx] <= 21:
            prediction = float(y[idx])
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```