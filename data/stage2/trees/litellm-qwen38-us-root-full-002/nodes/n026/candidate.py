"""
Seasonal shape ratio for short-lag origins, with damped trend and seasonal anchor fallbacks.

Mechanism:
- For short-lag origins (0 < gap_days <= 21), use last year's seasonal shape ratio:
  ratio = admissions(ly_target_date) / admissions(ly_current_date), where
  ly_current_date = last_observed_date - 52 weeks and ly_target_date = target_end_date - 52 weeks.
  The forecast is last_y * ratio. This captures non-linear acceleration during flu onset
  that a linear trend cannot.
- If the seasonal shape ratio cannot be computed (missing last-year observations, zero
  denominator, or non-finite ratio), fall back to the parent's damped linear trend
  (median slope of last up to 4 rows, 0.5 damping factor).
- If the damped trend also fails (fewer than 3 recent rows or no positive slope),
  fall back to the seasonal anchor (target - 52 weeks, nearest within 7 days, or
  median of 48-56 week window, or last_y, or 0).
- For long-lag origins (gap_days > 21), use the seasonal anchor directly.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deterministic O(n) per origin.

Deviation from parent: Replaced the damped linear trend as the primary short-lag
mechanism with the seasonal shape ratio, which better captures non-linear growth
during active flu season onset.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value for the row nearest to target_date within max_days."""
    if df.empty:
        return None
    diff = (df["date"] - target_date).dt.days.abs()
    near_mask = diff <= max_days
    if not near_mask.any():
        return None
    nearest_idx = diff[near_mask].idxmin()
    return float(df.loc[nearest_idx, "admissions"])


def compute_seasonal_anchor(df, target):
    """Compute seasonal anchor: value near target - 52 weeks."""
    anchor_date = target - timedelta(weeks=52)

    # Exact match
    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    # Nearest within 7 days
    diff = (df["date"] - anchor_date).dt.days.abs()
    near_mask = diff <= 7
    if near_mask.any():
        nearest_idx = diff[near_mask].idxmin()
        return float(df.loc[nearest_idx, "admissions"])

    # Median of rows between target - 56 weeks and target - 48 weeks
    lower = target - timedelta(weeks=56)
    upper = target - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    # Last value
    if not df.empty:
        return float(df.iloc[-1]["admissions"])

    return 0.0


def compute_damped_trend(df, last_date, last_y, gap_days):
    """Compute damped linear trend from last up to 4 recent rows. Returns None if preconditions fail."""
    cutoff = last_date - timedelta(days=35)
    recent = df[df["date"] >= cutoff]

    if len(recent) < 3:
        return None

    recent_tail = recent.tail(4).reset_index(drop=True)

    slopes = []
    for i in range(1, len(recent_tail)):
        delta_days = (recent_tail.loc[i, "date"] - recent_tail.loc[i - 1, "date"]).days
        if delta_days > 0:
            y_curr = float(recent_tail.loc[i, "admissions"])
            y_prev = float(recent_tail.loc[i - 1, "admissions"])
            slope_i = (y_curr - y_prev) / (delta_days / 7.0)
            slopes.append(slope_i)

    if not slopes:
        return None

    s = float(np.median(slopes))
    if not np.isfinite(s) or s <= 0:
        return None

    p = last_y + 0.5 * s * (gap_days / 7.0)
    if not np.isfinite(p) or p < 0:
        return None

    return p


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv(history_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last = df.iloc[-1]
        last_date = last["date"]
        last_y = float(last["admissions"])
        gap_days = (target - last_date).days

        prediction = None

        # Short-lag branch: try seasonal shape ratio first, then damped trend
        if 0 < gap_days <= 21:
            # Seasonal shape ratio
            ly_current_date = last_date - timedelta(weeks=52)
            ly_target_date = target - timedelta(weeks=52)

            ly_current_val = find_nearest_value(df, ly_current_date, max_days=7)
            ly_target_val = find_nearest_value(df, ly_target_date, max_days=7)

            if (
                ly_current_val is not None
                and ly_target_val is not None
                and ly_current_val > 0
            ):
                ratio = ly_target_val / ly_current_val
                if np.isfinite(ratio) and ratio >= 0:
                    p = last_y * ratio
                    if np.isfinite(p) and p >= 0:
                        prediction = p

            # Fallback: damped trend
            if prediction is None:
                prediction = compute_damped_trend(df, last_date, last_y, gap_days)

        # Long-lag or all fallbacks failed: seasonal anchor
        if prediction is None:
            prediction = compute_seasonal_anchor(df, target)

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
