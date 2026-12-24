

```python
"""
Short-lag clipped recent momentum on top of seasonal ratio.

Mechanism:
1. Compute the parent seasonal-ratio prediction unchanged:
   - analogue_date = target_end_date - 364 days, found via fallback chain
   - prior_year_date = last_observed_date - 364 days, found via exact/±7d match
   - parent_prediction = analogue_value * (last_obs_value / prior_year_value)
     (or analogue_value if prior_year_value is missing or <= 0)

2. Compute lag_days = (target_end_date - last_observed_date).days.
   If lag_days <= 28 and at least 3 rows exist:
     - last = final admissions value
     - prev2 = the two prior admissions values (rows at positions -2 and -3)
     - Keep only positive values from prev2; if none positive, factor = 1
     - Otherwise factor_raw = last / median(prev2_positive)
     - Clip factor_raw to [0.8, 1.25]
     - prediction = parent_prediction * factor
   If lag_days > 28, fewer than 3 rows, or factor nonfinite: factor = 1.

3. Clamp final prediction to finite nonnegative.

Rationale: At short lead times (<=28 days), the most recent weekly trajectory
captures rapid increases or decreases that the single-value YoY ratio does not
encode. The clipped momentum factor adjusts the parent estimate to reflect
recent acceleration or deceleration.

Check trace (control input):
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_obs_value = 2516
  lag_days = 14 (<= 28, enters short branch)
  prev2 = [1440, 1070], both positive
  factor_raw = 2516 / median(1440, 1070) = 2516 / 1255 ≈ 2.005
  Clipped to 1.25
  analogue_date = 2024-11-23 - 364d = 2023-11-25 → value = 4387
  prior_year_date = 2024-11-09 - 364d = 2023-11-11 → value = 2776
  parent_prediction = 4387 * (2516 / 2776) ≈ 3976.6
  prediction = 3976.6 * 1.25 ≈ 4970.7 (finite, nonnegative)
"""

import json
import os
import math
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
    """Find the annual analogue value with full fallback chain."""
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

    # Get last observation
    last_observed_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 1: Find analogue value (target_end_date - 364 days)
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Find prior-year counterpart of last observation
    prior_year_date = last_observed_date - pd.Timedelta(days=364)
    prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

    # Step 3: Apply seasonal ratio if possible (parent prediction)
    if prior_year_value is not None and prior_year_value > 0:
        ratio = last_obs_value / prior_year_value
        parent_prediction = analogue_value * ratio
    else:
        parent_prediction = analogue_value

    # Step 4: Short-lag clipped recent momentum
    lag_days = (target_end_date - last_observed_date).days
    factor = 1.0

    if lag_days <= 28 and len(df) >= 3:
        last = float(df["admissions"].iloc[-1])
        prev2 = [float(df["admissions"].iloc[-2]), float(df["admissions"].iloc[-3])]
        prev2_positive = [v for v in prev2 if v > 0]

        if len(prev2_positive) > 0:
            factor_raw = last / (sum(prev2_positive) / len(prev2_positive))
            if math.isfinite(factor_raw):
                factor = max(0.8, min(1.25, factor_raw))
            else:
                factor = 1.0
        else:
            factor = 1.0
    else:
        factor = 1.0

    prediction = parent_prediction * factor

    # Step 5: Clamp to finite nonnegative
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
```