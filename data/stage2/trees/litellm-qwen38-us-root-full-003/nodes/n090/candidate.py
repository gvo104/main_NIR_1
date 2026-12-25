"""
Seasonal-ratio projection for short-lag, previous-year same-week for long-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Compute gap_days = (target_end_date - last_date).days.
  5. If gap_days > 28: use long-lag logic (prev-year same-week within ±7 days, fallback y_last).
  6. If gap_days <= 28 (short-lag):
     a. target_anchor = target_end_date - 364 days. Find closest row within ±7 days → target_seasonal.
     b. ref_anchor = last_date - 364 days. Find closest row within ±7 days → ref_seasonal.
     c. If both found and ref_seasonal > 0: forecast = y_last * (target_seasonal / ref_seasonal).
     d. Fallback: linear trend (polyfit degree-1 on last min(6,len) observations, extrapolate to target_end_date).
        If N<3 or non-finite or negative, use y_last.
  7. Clip to max(0, forecast). Replace non-finite with 0.0.
  8. Write prediction.json.

Applicability:
  When the flu season is in a rapid growth or decay phase, the ratio of last year's
  target-week value to last year's reference-week value captures the seasonal shape
  that a linear trend misses. This encodes the known seasonal acceleration pattern,
  reducing MAE on short-lag origins.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28 → short-lag branch.
  target_anchor = 2024-11-23 - 364 = 2023-11-24. Closest within ±7: 2023-11-25 (4387).
  ref_anchor = 2024-11-09 - 364 = 2023-11-08. Closest within ±7: 2023-11-11 (2776).
  forecast = 2516 * (4387/2776) ≈ 3976.
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_row(df, anchor_date, max_days=7):
    """Find the row in df closest to anchor_date within max_days. Returns value or None."""
    day_diffs = (df["date"] - anchor_date).dt.days
    within = day_diffs.abs() <= max_days
    if within.any():
        candidates = df[within].copy()
        candidates["abs_diff"] = (candidates["date"] - anchor_date).dt.days.abs()
        candidates = candidates.sort_values(
            ["abs_diff", "date"], ascending=[True, True]
        )
        return float(candidates["admissions"].iloc[0])
    return None


def linear_trend_forecast(df, target_end_date, y_last):
    """Linear trend extrapolation as fallback."""
    N = min(6, len(df))
    if N < 3:
        return y_last
    recent = df.iloc[-N:]
    first_of_N = recent["date"].iloc[0]
    x = (recent["date"] - first_of_N).dt.days.astype(float).values
    y = recent["admissions"].astype(float).values
    x_target = (target_end_date - first_of_N).days
    try:
        coeffs = np.polyfit(x, y, 1)
        predicted = np.polyval(coeffs, x_target)
        if not np.isfinite(predicted) or predicted < 0:
            return y_last
        return float(predicted)
    except Exception:
        return y_last


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag: seasonal ratio method
            target_anchor = target_end_date - pd.Timedelta(days=364)
            ref_anchor = last_date - pd.Timedelta(days=364)

            target_seasonal = find_closest_row(df, target_anchor, max_days=7)
            ref_seasonal = find_closest_row(df, ref_anchor, max_days=7)

            if (
                target_seasonal is not None
                and ref_seasonal is not None
                and ref_seasonal > 0
            ):
                forecast = y_last * (target_seasonal / ref_seasonal)
            else:
                # Fallback to linear trend
                forecast = linear_trend_forecast(df, target_end_date, y_last)
        else:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)
            mask_exact = df["date"] == candidate
            if mask_exact.any():
                forecast = float(df.loc[mask_exact, "admissions"].iloc[0])
            else:
                day_diffs = (df["date"] - candidate).dt.days
                within_7 = day_diffs.abs() <= 7
                if within_7.any():
                    candidates = df[within_7].copy()
                    candidates["abs_diff"] = (
                        candidates["date"] - candidate
                    ).dt.days.abs()
                    candidates = candidates.sort_values(
                        ["abs_diff", "date"], ascending=[True, True]
                    )
                    forecast = float(candidates["admissions"].iloc[0])
                else:
                    forecast = y_last

    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
