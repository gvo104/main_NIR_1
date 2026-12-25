"""
Momentum-adjusted seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date, coerce
   admissions to numeric, drop NaNs.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 28: prediction = find_analogue_value(df, target_end_date)
   with full fallback chain (exact match, ±7 days, month median, last-52 median, 0).
4. If lag_days <= 28 (short-lag branch):
   a. Base prediction (YoY-scaled analogue):
      - analogue_value = find_analogue_value(df, target_end_date)
      - prior_year_value = find_value_near_date(df, last_observed_date - 364d, tol=7)
      - If prior_year_value > 0: base = analogue_value * (last_value / prior_year_value)
      - Else: base = analogue_value
   b. Current momentum:
      - Take last 4 observations (or fewer if < 4 rows).
      - Compute WoW ratios r_i = v[i]/v[i-1] for consecutive pairs where v[i-1] > 0.
      - If >= 2 valid ratios: current_momentum = exp(mean(log(r_i))).
      - Else: current_momentum = None.
   c. Last year momentum:
      - Find rows in df within ±21 days of analogue_date (target_end_date - 364d).
      - If >= 3 such rows exist: compute their consecutive WoW ratios (denominator > 0).
      - If >= 2 valid ratios: last_year_momentum = exp(mean(log(r_i))).
      - Else: last_year_momentum = None.
   d. If both momenta available and last_year_momentum > 0:
      momentum_ratio = current_momentum / last_year_momentum
      adjustment = momentum_ratio ** 0.5  (square-root dampening)
      prediction = base * adjustment
   e. Else: prediction = base (no momentum correction available).
5. Clamp: prediction = max(0.0, float(prediction)); if not finite, set to 0.0.
6. Write {"prediction": prediction} to ./working/prediction.json.

Applicability: During active flu seasons where the current trajectory deviates
from last year's pace, the damped momentum ratio captures the acceleration or
deceleration relative to the seasonal analogue, while the YoY-scaled base
anchors the prediction to the appropriate seasonal amplitude. The square-root
dampening prevents over-correction from noisy short-term ratios.

Deviation: None from the planner direction.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days.
    Returns None if no match found."""
    if len(df) == 0:
        return None

    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val
        return None

    # Within tolerance
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        val = float(exact.iloc[0]["admissions"])
        if np.isfinite(val):
            return val

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        val = float(df.loc[closest_idx, "admissions"])
        if np.isfinite(val):
            return val

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        val = float(candidates3["admissions"].median())
        if np.isfinite(val):
            return val

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    if len(last52) > 0:
        val = float(last52["admissions"].median())
        if np.isfinite(val):
            return val

    # Final fallback
    return 0.0


def compute_geometric_mean_ratios(values):
    """Compute geometric mean of consecutive ratios where denominator > 0.
    Returns None if fewer than 2 valid ratios."""
    ratios = []
    for i in range(1, len(values)):
        if values[i - 1] > 0 and np.isfinite(values[i - 1]) and np.isfinite(values[i]):
            r = values[i] / values[i - 1]
            if r > 0 and np.isfinite(r):
                ratios.append(r)
    if len(ratios) >= 2:
        return math.exp(np.mean(np.log(ratios)))
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days > 28:
        # Long-lag branch: use analogue value directly
        prediction = find_analogue_value(df, target_end_date)
    else:
        # Short-lag branch: momentum-adjusted seasonal ratio
        last_value = float(df["admissions"].iloc[-1])

        # a. Compute base prediction (YoY-scaled analogue)
        analogue_value = find_analogue_value(df, target_end_date)
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        if (
            prior_year_value is not None
            and np.isfinite(prior_year_value)
            and prior_year_value > 0
        ):
            base = analogue_value * (last_value / prior_year_value)
        else:
            base = analogue_value

        # b. Compute current momentum
        n_recent = min(4, len(df))
        recent_values = df["admissions"].tail(n_recent).values
        current_momentum = compute_geometric_mean_ratios(recent_values)

        # c. Compute last year momentum
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs_ly = (df["date"] - analogue_date).abs()
        mask_ly = date_diffs_ly <= pd.Timedelta(days=21)
        ly_rows = df[mask_ly].sort_values("date").reset_index(drop=True)

        last_year_momentum = None
        if len(ly_rows) >= 3:
            last_year_momentum = compute_geometric_mean_ratios(
                ly_rows["admissions"].values
            )

        # d. Apply momentum adjustment
        if (
            current_momentum is not None
            and last_year_momentum is not None
            and last_year_momentum > 0
        ):
            momentum_ratio = current_momentum / last_year_momentum
            adjustment = momentum_ratio**0.5  # square-root dampening
            prediction = base * adjustment
        else:
            prediction = base

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or np.isnan(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
