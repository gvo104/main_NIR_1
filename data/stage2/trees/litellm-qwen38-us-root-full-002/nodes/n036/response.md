

```python
"""
Seasonal ratio for all origins (no long-lag branch).

Mechanism:
1. Compute analogue_date = target_end_date - 364 days.
   Find analogue_value via fallback chain:
     a) Exact date match
     b) Closest date within ±7 days
     c) Median of rows in same calendar month ±1 month of previous year
     d) Median of last 52 rows
2. Compute prior_year_date = last_observed_date - 364 days.
   Find prior_year_value via exact match or ±7 days.
3. If prior_year_value is found and > 0:
     prediction = analogue_value * (last_obs_value / prior_year_value)
   Otherwise:
     prediction = analogue_value
4. Clamp to [0, inf), ensure finite.

Rationale: The parent's multi-year weighted anchor (weights 0.6^(k-1)) for
long-lag origins introduced downward bias by pulling toward earlier-year values.
The YoY seasonal ratio captures the current season's amplitude relative to last
year and is the dominant signal even when the last observation is months before
the target. Removing the long-lag branch and applying the seasonal ratio
uniformly across all 35 origins is expected to reduce MAE.

Check trace (control input):
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_obs_value = 2337
  analogue_date = 2024-11-16 - 364d = 2023-11-18 → value = 3422
  prior_year_date = 2024-04-27 - 364d = 2023-04-29 → value = 909
  prediction = 3422 * (2337 / 909) ≈ 8798.3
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

    # Step 3: Apply seasonal ratio if possible
    if prior_year_value is not None and prior_year_value > 0:
        ratio = last_obs_value / prior_year_value
        prediction = analogue_value * ratio
    else:
        prediction = analogue_value

    # Step 4: Clamp to [0, inf), ensure finite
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