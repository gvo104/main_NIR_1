#!/usr/bin/env python3
"""
Additive seasonal naive (seasonal differencing) for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance.
- Compute recent_anchor: nearest observation to (last_date - 365 days) within 7-day tolerance.
- Additive seasonal prediction: latest_admission + (target_anchor_value - recent_anchor_value).
  This captures the prior-year week-over-week change as an additive adjustment, which better
  reflects seasonal acceleration when the prior-year change is large relative to current level.
- Fit OLS linear trend to the last min(8, n) rows, projected to target date.
- If lag_days <= 30 and trend is available: prediction = 0.5 * additive_seasonal + 0.5 * trend_pred.
- Otherwise: prediction = additive_seasonal.
- Fallbacks: if recent_anchor is None, use target_anchor_value. If target_anchor is None,
  use latest_admission. If both None, use median of all admissions.
- Clip final prediction to 0.

Control check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, latest=182, lag_days=14
  target_anchor: 2024-11-23 - 365d = 2023-11-24 -> nearest is 2023-11-25 (534)
  recent_anchor: 2024-11-09 - 365d = 2023-11-09 -> nearest is 2023-11-11 (427)
  additive_seasonal = 182 + (534 - 427) = 289  (matches expected check)
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def compute_additive_seasonal(df, target_end_date, last_date, latest_admission):
    """Compute additive seasonal prediction using seasonal differencing."""
    # Find target_anchor: nearest row to target_end_date - 365 (or 364/366)
    target_anchor = None
    for offset in (365, 364, 366):
        target_date = target_end_date - pd.Timedelta(days=offset)
        target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
        if target_anchor is not None:
            break

    # Find recent_anchor: nearest row to last_date - 365 (or 364/366)
    recent_anchor = None
    for offset in (365, 364, 366):
        recent_date = last_date - pd.Timedelta(days=offset)
        recent_anchor = find_nearest_row(df, recent_date, tolerance_days=7)
        if recent_anchor is not None:
            break

    if target_anchor is not None and recent_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        recent_anchor_value = float(recent_anchor["admissions"])
        additive_seasonal = latest_admission + (
            target_anchor_value - recent_anchor_value
        )
        return additive_seasonal
    elif target_anchor is not None:
        # Fallback: if recent_anchor is None, use target_anchor_value
        return float(target_anchor["admissions"])
    elif recent_anchor is not None:
        # If target_anchor is None, use latest_admission per instructions
        return latest_admission
    else:
        # Both None: use median of all admissions
        return float(df["admissions"].median())


def compute_trend_pred(df, target_end_date, last_date):
    """
    Fit OLS linear trend to the last min(8, n) rows and project to target date.
    Returns None if fewer than 4 rows are available.
    """
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    # OLS linear fit: y = slope * x + intercept
    slope, intercept = np.polyfit(x, y, 1)

    # Target week index: the last row is at index trend_n - 1,
    # the target is lag_days/7 weeks beyond that.
    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index

    # Clip negative projections to 0
    if trend_pred < 0:
        trend_pred = 0.0

    return trend_pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        # Compute additive seasonal prediction
        additive_seasonal = compute_additive_seasonal(
            df, target_end_date, last_date, latest_admission
        )

        # Clip to 0 if negative
        additive_seasonal = max(0.0, additive_seasonal)

        # Compute trend prediction (may be None if insufficient data)
        trend_pred = compute_trend_pred(df, target_end_date, last_date)

        # Blend: use trend only when lag is short and trend is available
        if trend_pred is not None and lag_days <= 30:
            prediction = 0.5 * additive_seasonal + 0.5 * trend_pred
        else:
            prediction = additive_seasonal

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
