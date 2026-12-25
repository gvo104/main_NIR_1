

```python
"""
Seasonal ratio (YoY amplitude scaling): Annual analogue scaled by recent YoY ratio.

Mechanism:
1. Compute analogue_date = target_end_date - 364 days (52 weeks, same day-of-week).
   Find the analogue value using a fallback chain (exact, ±7 days, same-month median,
   last-52 median).
2. Compute lag = (target_end_date - last_observed_date).days.
3. If lag <= 28: find the 52-weeks-prior date of the last observation
   (last_date - 364 days). Look up its value in history (exact or ±7 days).
   If found and > 0, compute ratio = last_obs_value / prior_year_value.
   prediction = analogue_value * ratio. Clip at 0.
   If the prior-year counterpart is not found or is 0, fall back to raw analogue_value.
4. If lag > 28: prediction = analogue_value (no ratio applied, to avoid
   phase-mismatch bias).

Applicability: The ratio corrects for year-over-year level shifts when the
current season runs at a different intensity than last year. Most beneficial
for short-lag origins where we have a recent observation that can be compared
to its prior-year counterpart.

Deviation: None from the planner direction.
"""

import json
import os
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    # Within tolerance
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

    # Step 1: Compute analogue value
    analogue_value = find_analogue_value(df, target_end_date)

    # Step 2: Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag = (target_end_date - last_observed_date).days

    # Step 3: Apply YoY ratio if lag <= 28
    if lag <= 28:
        # Find prior-year counterpart of the last observation
        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        if prior_year_value is not None and prior_year_value > 0:
            ratio = last_obs_value / prior_year_value
            prediction = analogue_value * ratio
        else:
            # Fallback: no valid prior-year counterpart, use raw analogue
            prediction = analogue_value
    else:
        # Long lag: no ratio applied to avoid phase-mismatch bias
        prediction = analogue_value

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```