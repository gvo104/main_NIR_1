

```python
"""
Multiplicative Holt-Winters Seasonal Model for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Sort by date, deduplicate.
  3. Resample to W-SAT frequency over the full date range; fill gaps with linear interpolation then ffill.
  4. Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, forecast = last value.
  5. If n_obs >= 105: fit ExponentialSmoothing(y+1, trend='add', seasonal='mul', seasonal_periods=52,
     initialization_method='estimated'); forecast = fit.forecast(steps)[-1] - 1.
     The +1 shift avoids zero/negative values in the multiplicative seasonal component.
  6. If n_obs < 105 or multiplicative fit raises an exception: fall back to
     ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated')
     if n_obs >= 105, else ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated').
  7. Clamp forecast to >= 0.
  8. Write {'prediction': float(forecast)} to ./working/prediction.json.

Applicability:
  - Flu admissions exhibit proportional seasonal variation (peak ~200+ vs off-season ~0-20).
  - Multiplicative seasonal HW captures this proportional relationship: the seasonal amplitude
    scales with the level, which is the correct structure for this data.
  - Particularly effective for short-lag origins (within active seasonal cycle) where the
    seasonal component is well-estimated from recent in-season data.

Deviation from parent:
  - Replaces additive seasonal HW with multiplicative seasonal HW (trend='add', seasonal='mul').
  - Removes the seasonal naive blend; the multiplicative HW alone should capture the
    seasonal pattern more accurately for this proportional-amplitude data.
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

    # Resample to weekly Saturday frequency
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        forecast = float(y[-1])
    elif n_obs >= 105:
        # Primary: Multiplicative seasonal HW with +1 shift
        try:
            model = ExponentialSmoothing(
                y + 1,
                trend="add",
                seasonal="mul",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1]) - 1.0
        except Exception:
            # Fallback 1: Additive seasonal HW
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
            except Exception:
                # Fallback 2: Damped trend, no seasonality
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
    else:
        # Not enough data for seasonal model: damped trend only
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```