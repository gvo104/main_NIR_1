

```python
"""
Holt-Winters Additive Seasonal model for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate keeping last.
  - Reindex to a complete weekly Saturday grid from first to last date; interpolate missing values linearly, then ffill.
  - Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, return last value.
  - If n_obs >= 105: fit ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'). Forecast steps ahead, take last value.
  - If n_obs < 105 or seasonal fit fails: fit ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated'). Forecast steps ahead, take last value.
  - Clamp to max(0, forecast).
  - Write {'prediction': float(forecast)} to ./working/prediction.json.
  - Fallback: if all fits raise exceptions, return the last observation value.

Applicability:
  - For short-lag origins (14-day horizon), the model uses the recent trend and seasonal position
    to produce accurate 2-week-ahead forecasts. The additive trend captures the sharp seasonal
    onset (e.g., values rising from 2 to 34 over 6 weeks in early November).
  - For long-lag origins (up to 203 days), the 52-week seasonal component captures the full
    annual flu pattern, outperforming the parent's single-point YoY lookup which discards
    the full seasonal curve.
  - The additive decomposition is appropriate for influenza admissions where seasonal
    amplitude scales roughly with the base level.

Deviation from planner:
  - None. The implementation follows the planner's instructions directly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Compute forecast horizon in weeks
    steps = (target_end_date - last_obs_date).days // 7

    if steps <= 0:
        forecast = last_obs_value
    else:
        # Reindex to complete weekly Saturday grid to handle missing weeks
        first_date = history["date"].iloc[0]
        full_range = pd.date_range(start=first_date, end=last_obs_date, freq="W-SAT")
        series = history.set_index("date")["admissions"].reindex(full_range)
        series = series.interpolate(method="linear", limit_direction="both")
        series = series.ffill()

        y = series.values.astype(float)
        n_obs = len(y)

        forecast = None

        # Primary: Holt-Winters additive seasonal model (needs >= 2 full seasons)
        if n_obs >= 105:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                forecast = float(fc[-1])
            except Exception:
                forecast = None

        # Fallback: damped trend model (for short history or seasonal fit failure)
        if forecast is None:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                forecast = float(fc[-1])
            except Exception:
                forecast = last_obs_value

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```