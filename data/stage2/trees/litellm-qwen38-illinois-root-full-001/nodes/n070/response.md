

```python
"""
Short-lag momentum blend for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read ./input/history.csv and ./input/task.json; parse target_end_date.
  - Sort history by date, deduplicate keeping last.
  - Reindex to a complete W-SAT grid from first to last date; interpolate linearly, then ffill.
  - Compute steps = max(0, (target_end_date - last_date).days // 7). If steps <= 0, write last value.
  - Compute base: if grid length >= 105, fit additive seasonal ExponentialSmoothing (period=52)
    and forecast steps ahead; otherwise fit damped additive trend. On exception, base = last value.
  - Short-lag momentum blend: if gap_days = (target_end_date - last_date).days <= 14 and grid length >= 4:
      * Fit a line to the last min(6, len) grid values using x = 0..k-1.
      * trend = a + b*(k + steps - 1)  (extrapolate k+steps-1 steps from x=0)
      * If k >= 3, the last three values are strictly increasing, and trend > last value:
          prediction = 0.6 * base + 0.4 * trend
      * Otherwise: prediction = base
  - If base is not finite, use trend when available, else last value.
  - Clamp to finite nonnegative and write prediction.json.

Applicability:
  - For the 28 origins with a 14-day target gap, admissions during winter onset can follow
    short-term momentum. When the last three weekly admissions rise, blending the Holt-Winters
    estimate with a six-week linear trend captures the accelerating ramp that the smoothed
    seasonal/trend fit alone underestimates.
  - For long-lag origins (>14 days), the pure Holt-Winters seasonal forecast is used unchanged.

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
    gap_days = (target_end_date - last_obs_date).days
    steps = max(0, gap_days // 7)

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

        # Compute base forecast
        base = None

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
                base = float(fc[-1])
            except Exception:
                base = None

        # Fallback: damped trend model (for short history or seasonal fit failure)
        if base is None:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                base = float(fc[-1])
            except Exception:
                base = last_obs_value

        # Short-lag momentum blend
        trend = None
        if gap_days <= 14 and n_obs >= 4:
            k = min(6, n_obs)
            recent = y[-k:]
            x = np.arange(k, dtype=float)

            try:
                coeffs = np.polyfit(x, recent, 1)
                b_slope = coeffs[0]
                a_intercept = coeffs[1]
                trend = a_intercept + b_slope * (k + steps - 1)
            except Exception:
                trend = None

            # Check conditions for blending
            if (
                trend is not None
                and np.isfinite(trend)
                and k >= 3
                and recent[-1] > recent[-2] > recent[-3]
                and trend > last_obs_value
            ):
                if base is not None and np.isfinite(base):
                    forecast = 0.6 * base + 0.4 * trend
                else:
                    forecast = trend
            else:
                if base is not None and np.isfinite(base):
                    forecast = base
                elif trend is not None and np.isfinite(trend):
                    forecast = trend
                else:
                    forecast = last_obs_value
        else:
            if base is not None and np.isfinite(base):
                forecast = base
            else:
                forecast = last_obs_value

    # Clamp to finite nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = last_obs_value
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```