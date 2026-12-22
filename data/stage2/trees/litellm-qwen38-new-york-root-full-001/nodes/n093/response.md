

```python
#!/usr/bin/env python3
"""
Holt-Winters with peak-ratio seasonal scaling for long-lag origins.

Mechanism:
- When n >= 104 (at least 2 full seasons): Use statsmodels Holt-Winters
  (ExponentialSmoothing) with additive trend and additive seasonality
  (period=52). Forecast horizon = (target_end_date - last_date).days // 7 weeks.

- When n < 104 (insufficient for 2 full seasons): Use peak-ratio seasonal
  scaling instead of the parent's single-week ratio. The peak of the most
  recent season relative to the prior season's peak provides a more stable
  intensity scaling factor, reducing sensitivity to exact week placement on
  the declining tail of the season.

  Specifically:
  a. peak_recent = max(admissions[-52:]) if n >= 52, else max(admissions).
  b. peak_prior = max(admissions[:-52]) if n > 52, else 0.
  c. S_target = admissions value at row closest to (target_end_date - 364 days).
  d. If peak_prior > 0: prediction = S_target * (peak_recent / peak_prior).
  e. Else: fall back to single-week ratio (S_target * last_value / S_recent).

Fallbacks:
- Empty history: prediction = 0.
- If ExponentialSmoothing raises: fall back to peak-ratio method.
- Prediction clamped to >= 0.

Applicability: For long-lag origins (n < 104, 161-203 day gap), the last
observation sits on the declining tail of the previous season. The single-week
ratio (e.g., 163/37≈4.4) is highly sensitive to exact week placement on the
tail. Using the ratio of the most recent season's peak to the prior season's
peak provides a more stable intensity scaling factor, reducing variance in
the long-lag forecasts.
"""

import json
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def seasonal_ratio_fallback(df, target_end_date):
    """Single-week seasonal ratio fallback (parent's method)."""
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


def peak_ratio_fallback(df, target_end_date):
    """Peak-ratio seasonal scaling for long-lag origins (n < 104)."""
    n = len(df)
    if n == 0:
        return 0.0

    admissions = df["admissions"].values.astype(float)

    # a. peak_recent: max of last 52 rows (or all if fewer)
    if n >= 52:
        peak_recent = float(np.max(admissions[-52:]))
    else:
        peak_recent = float(np.max(admissions))

    # b. peak_prior: max of rows before the last 52
    if n > 52:
        peak_prior = float(np.max(admissions[:-52]))
    else:
        peak_prior = 0.0

    # c. S_target: admissions at row closest to target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_target = (df["date"] - target_last_year).abs()
    idx_target = diffs_target.idxmin()
    S_target = float(df["admissions"].iloc[idx_target])

    # d. Use peak-ratio if we have a valid prior peak
    if peak_prior > 0:
        prediction = S_target * (peak_recent / peak_prior)
    else:
        # e. Fall back to single-week ratio
        prediction = seasonal_ratio_fallback(df, target_end_date)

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
        # Insufficient for 2 full seasons: use peak-ratio fallback
        prediction = peak_ratio_fallback(df, target_end_date)
    else:
        # Holt-Winters path (same as parent)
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
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(forecast_steps)
                prediction = float(forecast[-1])
        except Exception:
            # Fallback to peak-ratio
            prediction = peak_ratio_fallback(df, target_end_date)

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```