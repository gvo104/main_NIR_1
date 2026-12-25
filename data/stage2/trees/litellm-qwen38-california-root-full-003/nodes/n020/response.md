

```python
"""
Blend Holt-Winters with seasonal naive anchor for weekly California influenza
hospital admissions forecasting.

Mechanism:
- For histories with >= 104 rows (2 full seasons): fit ExponentialSmoothing
  (additive damped trend, additive 52-week seasonal, estimated initialization).
  Forecast target_lag_weeks steps ahead.
- Compute seasonal_naive: the observation closest to (target_end_date - 364 days).
  If within 21 days, use that value as the seasonal anchor.
- If both HW forecast and seasonal_naive are available:
  prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
- If HW is available but seasonal_naive is not: use hw_forecast.
- If HW is not available (n < 104 or fit fails): use seasonal_naive if available,
  else overall mean.

Rationale:
For short-lag origins during rapid seasonal onset, the damped-trend HW model
under-predicts because the damping factor attenuates the trend. Blending with
the seasonal naive (last year same week) anchors the forecast to the previous
year's peak magnitude, reducing under-prediction when the current season is
tracking at or above last year's level.

Deviation from parent: The parent used HW alone when n >= 104 and seasonal
naive only as a fallback. This version blends the two when both are available,
which should improve accuracy particularly during seasonal onset periods.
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

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    hw_forecast = None
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            hw_forecast = float(forecast[-1])
        except Exception:
            hw_forecast = None

    # Combine forecasts
    if hw_forecast is not None and np.isfinite(hw_forecast):
        if seasonal_naive is not None:
            prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
        else:
            prediction = hw_forecast
    else:
        # HW not available: use seasonal naive or mean
        if seasonal_naive is not None:
            prediction = seasonal_naive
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