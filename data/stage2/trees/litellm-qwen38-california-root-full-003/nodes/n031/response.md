

```python
"""
Short-lag blend of seasonal ratio and linear trend for weekly California influenza hospital admissions.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap <= 21 days (short-lag branch):
   a. Compute ratio-based forecast exactly as parent (seasonal_base * latest_valid_ratio).
   b. Fit OLS to the last 6 observations (x=0..5, y=admissions) and extrapolate to
      the target week index (x = 5 + gap/7). Clip trend prediction to >= 0.
   c. Final prediction = 0.5 * ratio_forecast + 0.5 * trend_forecast.
   d. Fallbacks: if fewer than 6 observations, use only the ratio forecast.
      If no valid seasonal base, fall back to trend alone.
3. If gap > 21 days (long-lag branch): prediction = last finite observation (persistence).

Rationale: The parent's pure ratio forecast can be biased when the local trend is strong
(e.g., early-season ramp-up). Blending with a 6-point linear trend extrapolation at 50/50
weight captures both the seasonal scale and the local momentum, reducing error when the
ratio is inflated or deflated by early-season noise.

Control check (target_end_date=2024-11-23, last_date=2024-11-09, gap=14):
- Ratio: seasonal_base=459 (2023-11-25), ratio=142/231≈0.615, ratio_forecast≈282
- Trend: last 6 = [30,30,70,130,89,142], slope≈22.77, intercept≈24.9,
  x_target=5+14/7=7, trend≈184
- Blend: 0.5*282 + 0.5*184 ≈ 233 (expected ~231)
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Keep only finite rows
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)
    n = len(df)

    # --- Edge case: no finite rows ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 finite rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Compute gap ---
    last_date = df["date"].iloc[-1]
    gap = (target_end_date - last_date).days

    if gap > 21:
        # Long-lag branch: persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        if not np.isfinite(pred):
            pred = 0.0
        write_prediction(pred)
        return

    # --- Short-lag branch ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # Find seasonal base: nearest observation to target_ly
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    base_accepted = False
    seasonal_base = None

    if min_diff_days <= 21:
        candidate_val = float(df["admissions"].iloc[min_diff_idx])
        if candidate_val > 0:
            base_accepted = True
            seasonal_base = candidate_val

    # --- Compute ratio-based forecast ---
    ratio_forecast = None
    if base_accepted:
        ratio = None
        recent = df.tail(3)

        for i in range(len(recent) - 1, -1, -1):
            d = recent["date"].iloc[i]
            v = float(recent["admissions"].iloc[i])

            prior_target = d - pd.Timedelta(days=364)

            prior_diffs = (df["date"] - prior_target).abs()
            prior_idx = prior_diffs.idxmin()
            prior_diff_days = prior_diffs.loc[prior_idx].days
            w = float(df["admissions"].iloc[prior_idx])

            if prior_diff_days <= 21 and w > 0:
                ratio = v / w
                break

        if ratio is not None:
            ratio_forecast = seasonal_base * ratio
        else:
            ratio_forecast = seasonal_base

    # --- Compute trend-based forecast ---
    trend_forecast = None
    if n >= 6:
        last6 = df["admissions"].tail(6).values.astype(float)
        x = np.arange(6, dtype=float)
        x_mean = x.mean()
        y_mean = last6.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (last6 - y_mean))
        if ss_xx > 0:
            slope = ss_xy / ss_xx
            intercept = y_mean - slope * x_mean
            x_target = 5.0 + gap / 7.0
            trend_pred = intercept + slope * x_target
            trend_forecast = max(0.0, trend_pred)
        else:
            trend_forecast = max(0.0, float(last6[-1]))
    else:
        trend_forecast = None

    # --- Combine ---
    if ratio_forecast is not None and trend_forecast is not None:
        pred = 0.5 * ratio_forecast + 0.5 * trend_forecast
    elif ratio_forecast is not None:
        pred = ratio_forecast
    elif trend_forecast is not None:
        pred = trend_forecast
    else:
        pred = float(df["admissions"].iloc[-1])

    # --- Final safety: clip and ensure finite ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```