

```python
"""
Additive Seasonal Holt-Winters ETS for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Sort by date, deduplicate (keep last).
  3. Resample to W-SAT frequency over the full date range (first to last released date);
     fill gaps with linear interpolation then ffill.
  4. Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, forecast = last value.
  5. If n_obs >= 105: fit ExponentialSmoothing(y, trend='add', seasonal='add',
     seasonal_periods=52, initialization_method='estimated'); forecast = fit.forecast(steps)[-1].
  6. If n_obs < 105 or fit fails: fit ExponentialSmoothing(y, trend='add',
     damped_trend=True, initialization_method='estimated') when n_obs >= 3, otherwise use last_value.
  7. If any exception or nonfinite result occurs, use last_value.
  8. Clamp forecast to >= 0. Write {'prediction': float(forecast)} to ./working/prediction.json.

Applicability:
  - Flu admissions near zero in off-season make multiplicative seasonality problematic
    (amplitude scales with level, which is near zero).
  - Additive seasonal HW treats the seasonal component as a fixed offset from the trend,
    which is more appropriate when off-season values approach zero and in-season ramps
    are not strictly proportional to the level.
  - The additive seasonal component can be negative (pulling below trend) which is
    natural for off-season weeks.

Deviation from parent (n036):
  - Replaces multiplicative seasonal (seasonal='mul' with +1 shift) with additive seasonal
    (seasonal='add' directly on y). This avoids the multiplicative extrapolation issue
    where near-zero off-season values cause the +1 shifted series to have a near-constant
    multiplicative factor, losing seasonal signal. Ancestor n007 (additive seasonal HW)
    achieved MAE 252.94 vs parent n036 (multiplicative) MAE 436.36, confirming additive
    seasonality is a stronger assumption for this data.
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

    # Resample to weekly Saturday frequency
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    last_value = float(y[-1])

    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        forecast = last_value
    elif n_obs >= 105:
        # Primary: Additive seasonal HW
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
            # Fallback: Damped trend, no seasonality
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
            except Exception:
                forecast = last_value
    else:
        # Not enough data for seasonal model: damped trend only
        if n_obs >= 3:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
            except Exception:
                forecast = last_value
        else:
            forecast = last_value

    # Check for nonfinite
    if not np.isfinite(forecast):
        forecast = last_value

    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```