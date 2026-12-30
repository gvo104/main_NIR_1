

```python
"""
Holt-Winters Additive Seasonal Exponential Smoothing for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date. Resample to weekly frequency (Saturday) using reindex on a full weekly date range from first to last observation; fill missing with linear interpolation, then forward-fill.
  - If total observations >= 105 (2 full seasons + 1): fit statsmodels ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52. Forecast to target_end_date.
  - If fewer than 105 observations (fallback): fit Holt without seasonality (damped trend) and extrapolate.
  - Clamp forecast to >= 0.
  - Write to ./working/prediction.json.

Applicability:
  - Leverages the full 1-2 year seasonal pattern to forecast the annual flu cycle.
  - For short-lag origins (in-season, trending), the seasonal component provides the correct level.
  - For long-lag origins, the seasonal component provides the correct November/peak level without relying on trend extrapolation from spring.

Deviation from planner:
  - Uses initialization_method='estimated' (default MLE) rather than explicit initial_level_method/initial_trend_method, as the latter parameters may not be available in all statsmodels versions. The MLE approach jointly optimizes initial values with smoothing parameters, which is generally more robust.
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
    history = history.sort_values("date").drop_duplicates(subset="date", keep="last").reset_index(drop=True)

    # Resample to weekly frequency (Saturday)
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    # Create full weekly range of Saturdays
    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")

    # Reindex to full range
    series = history.set_index("date")["admissions"].reindex(full_range)

    # Fill missing: linear interpolation then forward-fill
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    # Compute forecast steps (number of weeks from last observation to target)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        # Target is at or before last observation; return last value
        forecast = float(y[-1])
    elif n_obs >= 105:
        # Holt-Winters additive seasonal model
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            # Fallback to Holt with damped trend (no seasonality)
            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        # Fallback: Holt with damped trend (no seasonality)
        model = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```