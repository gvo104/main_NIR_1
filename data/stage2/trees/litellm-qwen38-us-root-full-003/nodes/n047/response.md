

```python
"""
Exponentially weighted linear trend on full history for weekly US influenza hospital admissions forecasting.

Mechanism:
  - For short-lag origins (lag_days <= 28), fit a weighted linear regression to ALL
    observations using exponential decay weights (half-life = 4 weeks from the end).
    The slope captures current momentum while the full history stabilizes the intercept
    with seasonal context. Extrapolate the fitted line to target_end_date.
    Blend: forecast = 0.8 * trend_forecast + 0.2 * annual_analogue.

  - For long-lag origins (lag_days > 28), use the parent's interpolated
    persistence-analogue blend:
    forecast = w_p * persistence + (1 - w_p) * annual_analogue
    where w_p decays linearly from 1.0 at lag=28 to 0.2 at lag=178+.

  Short-lag branch details:
    1. x[i] = (date[i] - first_date).days for all observations.
    2. y[i] = admissions[i].
    3. w[i] = exp(-0.6931 * (n-1-i) / 4.0) — exponential decay with 4-week half-life.
    4. Weighted least squares: minimize sum(w_i * (y_i - (a*x_i + b))^2).
       slope = (sum_w * sum_xyw - sum_xw * sum_yw) / (sum_w * sum_xw2 - sum_xw^2)
       intercept = (sum_yw - slope * sum_xw) / sum_w
    5. trend_forecast = slope * target_x + intercept.
    6. Guard: if slope < 0 and trend_forecast < weighted_mean, use weighted_mean.
    7. Clip to max(0, trend_forecast).

  Annual analogue:
    Primary: observation closest to (target_end_date - 364 days).
    Fallback: ISO week match in a different year.
    Last resort: closest date to anchor.

Fallbacks:
  - If len(df) < 2: use persistence (or 0 if empty).
  - If len(df) < 4: unweighted linear on available rows.
  - If denominator < 1e-10: fall back to unweighted polyfit.
  - If annual not finite: use persistence.
  - Ensure output is finite and nonnegative.

Deviation note: None. Implements the direction exactly as specified.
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

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    # Primary: closest observation to anchor date
    date_diffs = (df["date"] - anchor).abs()
    closest_idx = date_diffs.idxmin()
    annual = float(df.loc[closest_idx, "admissions"])

    # Fallback: if the closest is more than 14 days away, try ISO week match
    if date_diffs[closest_idx].days > 14:
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df_tmp = df.copy()
        df_tmp["_iso_week"] = iso_cal["week"].astype(int)
        df_tmp["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df_tmp[
            (df_tmp["_iso_week"] == target_week) & (df_tmp["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])

    # Last resort safety: if annual is not finite, use persistence
    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: exponentially weighted linear trend on full history
        n = len(df)

        if n < 2:
            trend_forecast = persistence
        elif n < 4:
            # Not enough for weighted fit to be meaningful; use unweighted linear
            first_date = df["date"].iloc[0]
            x = (df["date"] - first_date).dt.days.values.astype(float)
            y = df["admissions"].values.astype(float)
            slope, intercept = np.polyfit(x, y, 1)
            target_x = float((target_end_date - first_date).days)
            trend_forecast = slope * target_x + intercept
            if trend_forecast < 0:
                trend_forecast = 0.0
        else:
            first_date = df["date"].iloc[0]
            x = (df["date"] - first_date).dt.days.values.astype(float)
            y = df["admissions"].values.astype(float)

            # Exponential weights: half-life 4 weeks from the end
            idx = np.arange(n)
            w = np.exp(-0.6931 * (n - 1 - idx) / 4.0)

            # Weighted least squares linear regression
            xw = x * w
            yw = y * w
            xw2 = x * x * w
            xyw = x * y * w

            sum_w = float(np.sum(w))
            sum_xw = float(np.sum(xw))
            sum_yw = float(np.sum(yw))
            sum_xw2 = float(np.sum(xw2))
            sum_xyw = float(np.sum(xyw))

            denom = sum_w * sum_xw2 - sum_xw * sum_xw

            if denom < 1e-10:
                # Degenerate case: fall back to unweighted
                slope, intercept = np.polyfit(x, y, 1)
            else:
                slope = (sum_w * sum_xyw - sum_xw * sum_yw) / denom
                intercept = (sum_yw - slope * sum_xw) / sum_w

            target_x = float((target_end_date - first_date).days)
            trend_forecast = slope * target_x + intercept

            # Guard: if slope < 0 and trend_forecast < weighted_mean, use weighted_mean
            weighted_mean = sum_yw / sum_w
            if slope < 0 and trend_forecast < weighted_mean:
                trend_forecast = weighted_mean

            # Clip to nonnegative
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Safety: ensure finite
            if not math.isfinite(trend_forecast):
                trend_forecast = weighted_mean

        # Blend with annual analogue
        forecast = 0.8 * trend_forecast + 0.2 * annual

    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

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