"""
Long-lag shrinkage seasonal ratio.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use parent's uniform seasonal ratio (analogue_value * last_obs/prior_year)
- If lag_days > 28:
  1. Find anchor candidates at target_end_date - 364*k for k=1,2,3 (exact or ±7 days)
  2. Use median of found candidates as anchor; if none found, fall back to parent's
     find_analogue_value chain
  3. Compute raw_scale = last_obs_value / prior_year_value (clipped to [0.5, 3.0])
  4. scale = 0.5 + 0.5 * raw_scale  (shrinks ratio toward 1)
  5. prediction = anchor * scale, clamped to finite nonnegative

Rationale: For long-lag origins (last observation months before target), the raw
YoY ratio can be extreme because it extrapolates a spring ratio to a winter target.
Shrinking the ratio toward 1 and using a multi-year median anchor reduces large
over/underpredictions on the ~7 long-lag origins without changing short-lag behavior.

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27 val=2337):
  lag_days = 203 > 28 → long branch
  anchor k=1: 2023-11-18 → 3422
  anchor k=2: 2022-11-19 → (if in history, included in median)
  anchor k=3: 2021-11-20 → not in history
  prior_year_date = 2023-04-29 → 909
  raw_scale = 2337/909 ≈ 2.571 (in [0.5,3.0])
  scale = 0.5 + 0.5*2.571 ≈ 1.786
  prediction = anchor * 1.786 (finite, nonnegative)
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Parent's full fallback chain for analogue value."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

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
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_observed_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute lag
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short-lag: parent behavior unchanged
        analogue_value = find_analogue_value(df, target_end_date)
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        if prior_year_value is not None and prior_year_value > 0:
            ratio = last_obs_value / prior_year_value
            prediction = analogue_value * ratio
        else:
            prediction = analogue_value
    else:
        # Long-lag: shrinkage seasonal ratio
        # Step 1: Find anchor candidates at target_end_date - 364*k for k=1,2,3
        anchor_candidates = []
        for k in range(1, 4):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)
            val = find_value_near_date(df, anchor_date, tolerance_days=7)
            if val is not None and math.isfinite(val):
                anchor_candidates.append(val)

        if anchor_candidates:
            anchor = float(np.median(anchor_candidates))
        else:
            # Fallback to parent's find_analogue_value
            anchor = find_analogue_value(df, target_end_date)

        # Step 2: Compute raw_scale
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        if (
            prior_year_value is not None
            and prior_year_value > 0
            and math.isfinite(prior_year_value)
        ):
            raw_scale = last_obs_value / prior_year_value
        else:
            raw_scale = 1.0

        # Step 3: Clip and shrink
        raw_scale = max(0.5, min(3.0, raw_scale))
        scale = 0.5 + 0.5 * raw_scale

        # Step 4: Prediction
        prediction = anchor * scale

    # Clamp to finite nonnegative
    prediction = float(prediction)
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
