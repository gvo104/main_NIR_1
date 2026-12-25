

```python
#!/usr/bin/env python3
"""
No-trend Holt-Winters (level + seasonal only) for weekly NY flu admissions forecasting.

Mechanism:
- When n >= 104 (at least 2 full seasons): Use statsmodels ExponentialSmoothing
  with additive seasonality (period=52) and NO trend (trend=None). This learns
  the 52-week seasonal profile and a level, but does not extrapolate a trend
  component. The rationale is that with only 1-2.6 independent seasonal cycles,
  the additive trend is poorly identified and likely captures the seasonal
  rise/fall rather than a true secular trend. Removing it reduces overfitting
  and should lower MAE on short-lag origins where the model is active.
  Forecast horizon = (target_end_date - last_date).days // 7 weeks.
  prediction = max(0, forecast value at the target horizon).

- When n < 104 (insufficient for 2 full seasons): Fall back to single-week
  seasonal ratio: S_target * (last_value / S_recent), where S_target is
  the observation closest to target_end_date - 364 days and S_recent is
  the observation closest to last_date - 364 days. If S_recent == 0,
  fall back to S_target.

Fallbacks:
- Empty history: prediction = 0.
- If ExponentialSmoothing raises an exception: fall back to single-week ratio.
- Prediction clamped to >= 0.

Applicability: Most useful when the seasonal shape is stable year-over-year
and the apparent drift in the data is due to the seasonal cycle itself
(rising into peak, falling after peak) rather than a genuine long-term trend.
"""

import json
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def seasonal_ratio_fallback(df, target_end_date):
    """Single-week seasonal ratio fallback."""
    n = len(df)
    if n == 0:
        return 0.0

    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # S_target: admissions of row closest to target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_target = (df["date"] - target_last_year).abs()
    idx_target = diffs_target.idxmin()
    S_target = float(df["admissions"].iloc[idx_target])

    # S_recent: admissions of row closest to last_date - 364 days
    recent_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - recent_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    S_recent = float(df["admissions"].iloc[idx_recent])

    if S_recent > 0:
        prediction = S_target * (last_value / S_recent)
    else:
        prediction = S_target

    return max(0.0, prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n < 104:
        # Insufficient for 2 full seasons: use seasonal ratio fallback
        prediction = seasonal_ratio_fallback(df, target_end_date)
    else:
        # No-trend Holt-Winters path
        try:
            series = df["admissions"].astype(float).values

            # Compute forecast steps from last observation to target
            last_date = df["date"].iloc[-1]
            forecast_steps = (target_end_date - last_date).days // 7

            if forecast_steps <= 0:
                # Target is at or before last observation (safety)
                prediction = float(series[-1])
            else:
                model = ExponentialSmoothing(
                    series,
                    trend=None,
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(forecast_steps)
                prediction = float(forecast[-1])
        except Exception:
            # Fallback to seasonal ratio
            prediction = seasonal_ratio_fallback(df, target_end_date)

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```