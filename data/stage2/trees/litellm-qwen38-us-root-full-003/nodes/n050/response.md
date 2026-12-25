

```python
"""
3-point linear trend blend for weekly US influenza hospital admissions.

Mechanism:
  - For short/mid-lag origins (lag_days <= 100):
    1. Take the last n=min(3, len(df)) rows.
    2. Fit a linear regression of admissions on row index (0..n-1).
    3. Compute trend_forecast = fitted value at index n (one step ahead).
    4. Compute R² of the fit.
    5. If R² >= 0.5 and n >= 3: step_e = 0.5 * trend_forecast + 0.5 * persistence
       Otherwise: step_e = persistence
    6. Apply annual-analogue blend:
       if lag_days <= 28: w_p = 1.0
       elif lag_days <= 178: w_p = 1.0 - (lag_days-28)/150*0.8
       else: w_p = 0.2
       Final = w_p * step_e + (1-w_p) * annual

  - For long-lag origins (lag_days > 100): retain parent's cross-season scale factor.

  Rationale for 3-point window:
    During the rapid rise phase (which dominates short-lag error), a 6-point fit is
    diluted by older, lower values, underestimating the next step. A 3-point fit
    captures the current momentum more accurately, reducing MAE on the 28 short-lag
    origins.

  Fallbacks:
    - If history has 0 rows, output 0.0.
    - If trend_forecast is negative, clip to 0.
    - If R² is undefined (zero variance), treat as no trend (use persistence).
    - If len(df) < 3, use persistence directly.
    - Ensure output is finite and nonnegative.

  Deviation from plan: None. The plan's "row index" is implemented as sequential
  integer positions (0..n-1) over the last n rows, which captures the local
  momentum regardless of any calendar gaps within those rows.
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
        # Short/mid-lag branch with 3-point linear trend blend
        n = min(3, len(df))

        if n >= 3:
            # Take last n rows
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # Fit linear regression: y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)

            # Trend forecast at index n (one step ahead)
            trend_forecast = slope * n + intercept

            # Clip negative trend
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Compute R²
            y_pred = slope * x + intercept
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))

            if ss_tot > 0:
                r_squared = 1.0 - ss_res / ss_tot
            else:
                # All values identical; no meaningful trend
                r_squared = 0.0

            if r_squared >= 0.5:
                step_e = 0.5 * trend_forecast + 0.5 * persistence
            else:
                step_e = persistence
        else:
            # Fewer than 3 rows, use persistence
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