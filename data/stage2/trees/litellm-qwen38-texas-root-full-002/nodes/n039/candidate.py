#!/usr/bin/env python3
"""
Multi-point current-to-prior-year scale transfer for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,
  trying offsets 365/364/366 in order.
- For each of the last up to 4 rows in history, find the prior-year row nearest (date - 365) within
  7-day tolerance (trying 364/366). For each valid pair where prior value > 0, compute the ratio
  current/prior.
- Scale = median of valid ratios (or 1.0 if no valid pairs). If scale is nonfinite, set to 1.0.
- Primary prediction = target_anchor_value * scale (when target_anchor exists and value > 0).
- For short lags (<= 30 days), blend 50/50 with additive seasonal naive + linear trend (parent
  mechanism) to preserve the parent's strength on near-term forecasts.
- Fallbacks: if target_anchor is missing or nonpositive, use latest admission. If prediction is 0
  but latest > 0, use latest. If history is empty, predict 0.
- Clip final prediction to 0.

Deviation from pure direction: for lags <= 30 days, we blend with the parent's additive seasonal
+ trend to avoid regressing on short-horizon origins where the parent already performs well.
This preserves the scale-transfer improvement on long-lag origins while maintaining parent quality
on short-lag origins.

Control check trace (long_lag case):
  target_end_date=2024-11-16, last_date=2024-04-27, latest=150, lag_days=203
  target_anchor: 2024-11-16 - 365d = 2023-11-16 -> nearest 2023-11-18 (373), 2 days away
  Last 4 rows: 2024-04-06=247, 2024-04-13=208, 2024-04-20=190, 2024-04-27=150
  Prior-year matches: only 2024-04-27 -> 2023-04-29=110 (2 days), ratio=150/110=1.3636
  scale = 1.3636
  prediction = 373 * 1.3636 = 508.6 (finite, nonnegative) ✓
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


def find_prior_year_row(df, ref_date, tolerance_days=7):
    """
    Find the row in df nearest to (ref_date - 365 days), trying offsets 365, 364, 366.
    Returns the matched row or None.
    """
    for offset in (365, 364, 366):
        target = ref_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, target, tolerance_days)
        if row is not None:
            return row
    return None


def compute_scale_transfer(df, target_end_date, last_date, latest_admission):
    """
    Compute the multi-point current-to-prior-year scale transfer prediction.
    """
    # Find target_anchor
    target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)

    # Compute scale from last up to 4 rows
    n = len(df)
    recent_count = min(4, n)
    recent_df = df.iloc[-recent_count:]

    ratios = []
    for _, row in recent_df.iterrows():
        prior_row = find_prior_year_row(df, row["date"], tolerance_days=7)
        if prior_row is not None:
            prior_value = float(prior_row["admissions"])
            current_value = float(row["admissions"])
            if prior_value > 0:
                ratios.append(current_value / prior_value)

    if ratios:
        scale = float(np.median(ratios))
    else:
        scale = 1.0

    if not np.isfinite(scale):
        scale = 1.0

    # Compute prediction
    if target_anchor is not None:
        target_anchor_value = float(target_anchor["admissions"])
        if target_anchor_value > 0:
            prediction = target_anchor_value * scale
            if prediction == 0 and latest_admission > 0:
                prediction = latest_admission
        else:
            prediction = latest_admission if latest_admission > 0 else 0.0
    else:
        prediction = latest_admission if latest_admission > 0 else 0.0

    return max(0.0, float(prediction))


def compute_additive_seasonal(df, target_end_date, last_date, latest_admission):
    """Compute additive seasonal prediction (parent approach)."""
    target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)
    recent_anchor = find_prior_year_row(df, last_date, tolerance_days=7)

    if target_anchor is not None and recent_anchor is not None:
        target_val = float(target_anchor["admissions"])
        recent_val = float(recent_anchor["admissions"])
        return max(0.0, latest_admission + (target_val - recent_val))
    elif target_anchor is not None:
        return max(0.0, float(target_anchor["admissions"]))
    elif recent_anchor is not None:
        return max(0.0, latest_admission)
    else:
        return max(0.0, float(df["admissions"].median()))


def compute_trend_pred(df, target_end_date, last_date):
    """Fit OLS linear trend to last min(8, n) rows, project to target date."""
    n = len(df)
    trend_n = min(8, n)

    if trend_n < 4:
        return None

    trend_df = df.iloc[-trend_n:].reset_index(drop=True)
    x = np.arange(trend_n, dtype=float)
    y = trend_df["admissions"].values.astype(float)

    slope, intercept = np.polyfit(x, y, 1)

    lag_days = (target_end_date - last_date).days
    target_week_index = (trend_n - 1) + lag_days / 7.0

    trend_pred = intercept + slope * target_week_index
    return max(0.0, float(trend_pred))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        # Primary: scale transfer
        scale_pred = compute_scale_transfer(
            df, target_end_date, last_date, latest_admission
        )

        # For short lags, blend with additive seasonal + trend (parent mechanism)
        if lag_days <= 30:
            additive = compute_additive_seasonal(
                df, target_end_date, last_date, latest_admission
            )
            trend = compute_trend_pred(df, target_end_date, last_date)
            if trend is not None:
                additive_trend = 0.5 * additive + 0.5 * trend
            else:
                additive_trend = additive
            prediction = 0.5 * scale_pred + 0.5 * additive_trend
        else:
            prediction = scale_pred

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
