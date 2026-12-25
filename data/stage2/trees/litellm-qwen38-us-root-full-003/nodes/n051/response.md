

```python
"""
Holt's exponential smoothing for short-lag forecasting of weekly US influenza
hospital admissions.

Mechanism:
  - For short/mid-lag origins (lag_days <= 100):
    1. Take the last n=min(6, len(df)) rows.
    2. Initialize L=y[0], T=y[1]-y[0].
    3. For t=2..n-1: L=α*y[t]+(1-α)*(L+T); T=β*(L_new-L_old)+(1-β)*T.
       Use α=0.7, β=0.5 (fixed, deterministic).
    4. holt_forecast = L + T.
    5. Clip holt_forecast to 0 if negative.
    6. step_e = 0.5*holt_forecast + 0.5*persistence.
       Fallback: if n<2, step_e=persistence.
    7. Apply annual-analogue blend:
       if lag_days <= 28: w_p = 1.0
       elif lag_days <= 178: w_p = 1.0 - (lag_days-28)/150*0.8
       else: w_p = 0.2
       Final = w_p * step_e + (1-w_p) * annual

  - For long-lag origins (lag_days > 100): retain cross-season scale factor.

  Fallbacks:
    - If history has 0 rows, output 0.0.
    - If holt_forecast is negative, clip to 0.
    - Ensure output is finite and nonnegative.

  Deviation from plan: None. The Holt's method is implemented exactly as
  specified with fixed α=0.7, β=0.5. The annual-analogue blend and long-lag
  branch are preserved from the parent unchanged.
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

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue: observation closest to (target_end_date - 364 days)
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    if lag_days <= 100:
        # Short/mid-lag branch with Holt's exponential smoothing
        n = min(6, len(df))

        if n >= 2:
            # Take last n rows
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)

            # Initialize Holt's method
            alpha = 0.7
            beta = 0.5
            L = y[0]
            T = y[1] - y[0]

            # Iterate from t=2 to n-1
            for t in range(2, n):
                L_old = L
                L_new = alpha * y[t] + (1.0 - alpha) * (L_old + T)
                T_new = beta * (L_new - L_old) + (1.0 - beta) * T
                L = L_new
                T = T_new

            # One-step-ahead forecast
            holt_forecast = L + T

            # Clip negative
            if holt_forecast < 0:
                holt_forecast = 0.0

            # Blend with persistence
            step_e = 0.5 * holt_forecast + 0.5 * persistence
        else:
            # n < 2: fallback to persistence
            step_e = persistence

        # Apply annual-analogue blend
        if lag_days <= 28:
            w_p = 1.0
        elif lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * step_e + (1.0 - w_p) * annual
    else:
        # Long-lag branch: cross-season scale factor (unchanged from parent)
        n_recent = min(26, len(df))
        recent_df = df.iloc[-n_recent:]
        current_peak = float(recent_df["admissions"].max())
        current_peak_idx = recent_df["admissions"].idxmax()
        current_peak_date = df.loc[current_peak_idx, "date"]

        prior_center = current_peak_date - pd.Timedelta(days=364)
        window_start = prior_center - pd.Timedelta(days=91)
        window_end = prior_center + pd.Timedelta(days=91)

        prior_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        prior_df = df[prior_mask]

        if len(prior_df) > 0:
            prior_peak = float(prior_df["admissions"].max())
            if prior_peak > 0:
                scale = current_peak / prior_peak
                scale = max(0.5, min(2.0, scale))
            else:
                scale = 1.0
        else:
            scale = 1.0

        scaled_analogue = annual * scale
        forecast = 0.2 * persistence + 0.8 * scaled_analogue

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