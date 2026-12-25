

```python
"""
Holt's linear exponential smoothing for short-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  - For short-lag origins (lag_days <= 28), apply Holt's linear exponential smoothing
    (alpha=0.5, beta=0.3) over the entire history to estimate the current level and trend.
    The forecast is level + trend * h where h = lag_days / 7.0 (weeks ahead).
    This is blended 0.8/0.2 with the annual analogue.
  - For long-lag origins (lag_days > 28), retain the parent's interpolated
    persistence-analogue blend.

  Short-lag branch:
    1. Initialize: level = y[0], trend = (y[1] - y[0]) / 7.0 (per-week).
    2. For i = 1 to n-1:
       prev_level = level
       level = alpha * y[i] + (1 - alpha) * (level + trend)
       trend = beta * (level - prev_level) + (1 - beta) * trend
    3. h = lag_days / 7.0
    4. forecast_raw = max(0, level + trend * h)
    5. Blend: forecast = 0.8 * forecast_raw + 0.2 * annual_analogue

  Long-lag branch (parent logic):
    forecast = w_p * persistence + (1 - w_p) * annual_analogue
    where w_p = max(0.2, 1.0 - (lag_days - 28) / 150.0 * 0.8)

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If fewer than 3 rows available, use mean of admissions.
  - If any value non-finite, use persistence (last finite value).
  - If annual analogue cannot be computed, set equal to persistence.
  - Ensure output is finite and nonnegative.

Deviation note: The direction specifies initializing trend as (y[1] - y[0]) / 7.0,
which assumes the first two observations are one week apart. Since the data is weekly
(Saturdays), this is valid. The recursion starts at i=1 as specified, meaning y[1]
is used in both the initialization and the first update step.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Check for non-finite values
    y = df["admissions"].values.astype(float)
    if not np.all(np.isfinite(y)):
        finite_mask = np.isfinite(y)
        persistence = float(y[finite_mask][-1]) if finite_mask.any() else 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": persistence}, f)
        return

    # Persistence: last observed value
    persistence = float(y[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Fallback: if fewer than 3 rows, use mean
    if len(df) < 3:
        forecast = float(np.mean(y))
        forecast = max(0.0, forecast)
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find observation closest to anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df_temp = df.copy()
        df_temp["_iso_week"] = iso_cal["week"].astype(int)
        df_temp["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df_temp[
            (df_temp["_iso_week"] == target_week) & (df_temp["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: Holt's linear exponential smoothing
        alpha = 0.5
        beta = 0.3

        # Initialize
        level = float(y[0])
        trend = (float(y[1]) - float(y[0])) / 7.0

        # Recurse from i=1 to n-1
        for i in range(1, len(y)):
            prev_level = level
            level = alpha * float(y[i]) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * trend

        # Forecast
        h = lag_days / 7.0
        forecast_raw = level + trend * h
        forecast_raw = max(0.0, forecast_raw)

        # Blend with annual analogue
        forecast = 0.8 * forecast_raw + 0.2 * annual
    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        w_p = max(0.2, 1.0 - (lag_days - 28) / 150.0 * 0.8)
        w_p = max(0.0, min(1.0, w_p))

        forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```