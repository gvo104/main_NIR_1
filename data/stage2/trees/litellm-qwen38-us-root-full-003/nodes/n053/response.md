

```python
"""
Trend-adjusted persistence for short-lag origins with damped ratio seasonal transfer for long-lag.

Mechanism:
  - For short-lag origins (lag_days <= 28):
    1. Take the last min(6, len(df)) rows.
    2. Fit OLS linear regression with x = [0, 1, ..., n-1] and y = admissions.
    3. trend_forecast = predicted value at x = n (one step beyond last observation).
    4. forecast = 0.7 * persistence + 0.3 * trend_forecast.
    5. Clamp forecast to [0, 3 * persistence] to avoid extreme extrapolation.

  - For mid-lag origins (29 <= lag_days <= 100):
    Retain parent's linear weight decay logic:
    w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
    forecast = w_p * persistence + (1.0 - w_p) * annual

  - For long-lag origins (lag_days > 100):
    Retain parent's damped ratio seasonal transfer logic unchanged.

  Fallbacks:
    - If fewer than 3 observations, use pure persistence.
    - If regression slope is non-finite, use pure persistence.
    - If history has 0 rows, output 0.0.
    - Ensure output is finite and nonnegative.

  Rationale: During influenza season ramp-up or decline, the recent linear trend
  contains predictive information that pure persistence discards. The 70/30 blend
  captures direction and magnitude of weekly change while remaining conservative
  to avoid overshooting during plateaus.

  Deviation from plan: None. The implementation follows the selected direction
  exactly, using calendar dates for all lookups.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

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

    if lag_days <= 28:
        # Short-lag: trend-adjusted persistence
        n_recent = min(6, len(df))
        if n_recent < 3:
            forecast = persistence
        else:
            recent = df.iloc[-n_recent:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n_recent, dtype=float)

            # OLS: slope and intercept
            x_mean = x.mean()
            y_mean = y.mean()
            sxx = np.sum((x - x_mean) ** 2)
            sxy = np.sum((x - x_mean) * (y - y_mean))

            if sxx == 0 or not math.isfinite(sxy):
                forecast = persistence
            else:
                slope = sxy / sxx
                intercept = y_mean - slope * x_mean

                if not math.isfinite(slope) or not math.isfinite(intercept):
                    forecast = persistence
                else:
                    trend_forecast = intercept + slope * n_recent
                    forecast = 0.7 * persistence + 0.3 * trend_forecast
                    # Clamp to [0, 3 * persistence]
                    forecast = max(0.0, min(3.0 * persistence, forecast))

    elif lag_days <= 100:
        # Mid-lag: parent's linear weight decay
        w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual

    else:
        # Long-lag: damped ratio seasonal transfer (parent logic unchanged)
        prior_anchor = last_obs_date - pd.Timedelta(days=364)
        prior_diffs = (df["date"] - prior_anchor).abs()
        prior_closest_idx = prior_diffs.idxmin()
        prior_ref = float(df.loc[prior_closest_idx, "admissions"])
        prior_ref_date = df.loc[prior_closest_idx, "date"]
        prior_ref_gap = abs((prior_ref_date - prior_anchor).days)

        if prior_ref > 0 and prior_ref_gap <= 21:
            ratio = persistence / prior_ref
            damped = math.sqrt(ratio)
        else:
            damped = None

        if damped is not None:
            ratio_forecast = damped * annual
            forecast = 0.3 * persistence + 0.7 * ratio_forecast
        else:
            # Fallback: peak-based scale factor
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