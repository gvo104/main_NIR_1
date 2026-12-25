

```python
"""
Lag-conditional forecasting for weekly California influenza hospital admissions.

Mechanism:
- For short-lag origins (target_lag_days <= 14) with sufficient history (n >= 104):
  Fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal,
  estimated initialization). Forecast target_lag_weeks steps ahead.
  Use the pure HW forecast without blending.
- For long-lag origins (target_lag_days > 14) or insufficient history (n < 104):
  Use seasonal naive (observation closest to target_end_date - 364 days,
  if within 21 days); otherwise use overall mean.

Rationale:
During rapid seasonal onset (Oct-Nov), the seasonal naive anchor (e.g., last
year's peak ~459) is much higher than the current trajectory. Blending with
seasonal naive (as in the parent) systematically over-predicts. Pure HW with
damped trend better captures the current upward trajectory for short-lag
origins. For long-lag origins where HW cannot be reliably fitted (n < 104),
seasonal naive provides a reasonable anchor.

Deviation from parent: The parent blended 0.6*HW + 0.4*seasonal_naive for all
origins where both were available. This version removes the blend for short-lag
origins, recovering pure-HW performance while preserving the seasonal naive
fallback for long-lag origins.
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
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Decision: pure HW for short-lag with enough data, else seasonal naive/mean
    prediction = None

    if target_lag_days <= 14 and n >= 104:
        # Short-lag with sufficient history: use pure HW (no blend)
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
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

        # If HW failed, fall back to seasonal naive or mean
        if prediction is None or not np.isfinite(prediction):
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(np.mean(y))
    else:
        # Long-lag or insufficient history: seasonal naive or mean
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