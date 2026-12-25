

```python
"""
Same-week-last-year seasonal forecast for long-lag origins, blended with ratio+trend for short-lag.

Mechanism:
1. Determine the gap between the last observed date and target_end_date.
2. If gap > 21 days (long-lag branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the row in history whose date is closest to target_ly.
   c. If the absolute date difference is <= 21 days and the value is finite and > 0,
      use that value as the forecast (same-week-last-year seasonal base).
   d. Fallback: if no valid seasonal base is found, use the last finite observation (persistence).
3. If gap <= 21 days (short-lag branch):
   a. Compute ratio-based forecast (seasonal_base * latest_valid_ratio).
   b. Fit OLS to the last 6 observations and extrapolate to the target week.
   c. Final prediction = 0.5 * ratio_forecast + 0.5 * trend_forecast.
   d. Fallbacks as in parent.

Rationale: For long-lag origins (e.g., gap=203 days), the last observation is from a
completely different season (spring ~150) while the target falls in winter flu season (~360).
The same-week-last-year observation directly captures the seasonal level, dramatically
reducing error on the 7 long-lag origins where persistence would be far from the target.

Control check (target_end_date=2024-11-16, last_date=2024-04-27, gap=203):
- Long-lag branch triggered (gap > 21).
- target_ly = 2024-11-16 - 364 = 2023-11-18.
- Closest observation to 2023-11-18 is 2023-11-18 with 360 admissions.
- |diff| = 0 <= 21, value = 360 > 0, so forecast = 360.
- This matches the expected result (not 151 from persistence).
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
        # Long-lag branch: same-week-last-year seasonal forecast
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to target_ly
        diffs = (df["date"] - target_ly).abs()
        min_diff_idx = diffs.idxmin()
        min_diff_days = diffs.loc[min_diff_idx].days

        pred = None
        if min_diff_days <= 21:
            candidate_val = float(df["admissions"].iloc[min_diff_idx])
            if np.isfinite(candidate_val) and candidate_val > 0:
                pred = candidate_val

        # Fallback: persistence (last finite observation)
        if pred is None:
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