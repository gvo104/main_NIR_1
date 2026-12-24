

```python
"""
Seasonal ratio for short-lag origins with damped trend fallback and annual analogue for long-lag.

Mechanism:
- Compute lag = (target_end_date - last_observed_date).days.
- If lag <= 28 (short-lag origin):
  1. Compute last_year_target_date = target_end_date - 364 days.
     Search history for a row with date == last_year_target_date (exact) or within ±7 days.
     Take its admissions value as LY_target.
  2. Compute last_year_pos_date = last_observed_date - 364 days.
     Search history for a row with date == last_year_pos_date (exact) or within ±7 days.
     Take its admissions value as LY_pos.
  3. If both LY_target and LY_pos are found and LY_pos > 0:
     prediction = LY_target * (last_value / LY_pos). Clip at 0.
  4. Fallback: if either LY_target or LY_pos is not found, or LY_pos == 0,
     use damped trend (0.4 * OLS_slope * gap_days + last_value, clipped at 0).
- If lag > 28 (long-lag origin): retain annual analogue fallback chain unchanged
  (exact 364-day match, ±7 days, same-month±1 prev-year median, last-52 median).
- If no rows at all: prediction = 0.

Rationale: During the rising phase of flu season the trajectory is convex (accelerating),
so a linear trend under-predicts the 14-day-ahead target. Using last year's seasonal
shape as a template—scaled by the ratio of the current last observed value to the same
calendar position last year—captures the non-linear shape and should reduce MAE.

Control check: target_end_date=2024-11-23, last_observed_date=2024-11-09, last_value=2516.
last_year_target_date = 2023-11-25 → LY_target=4387
last_year_pos_date = 2023-11-11 → LY_pos=2776
prediction = 4387 * (2516/2776) ≈ 3975.7 (in expected range [3500, 4500])
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_offset_days=7):
    """Find the admissions value for a date matching target_date exactly or within ±max_offset_days."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Within ±max_offset_days
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_offset_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_value = float(df.iloc[-1]["admissions"])
        lag = (target_end_date - last_observed_date).days

        if lag <= 28:
            # Short-lag: seasonal ratio
            last_year_target_date = target_end_date - pd.Timedelta(days=364)
            last_year_pos_date = last_observed_date - pd.Timedelta(days=364)

            LY_target = find_closest_value(df, last_year_target_date)
            LY_pos = find_closest_value(df, last_year_pos_date)

            if LY_target is not None and LY_pos is not None and LY_pos > 0:
                prediction = LY_target * (last_value / LY_pos)
                prediction = max(0.0, prediction)
            else:
                # Fallback: damped trend
                n = min(6, len(df))
                if n < 3:
                    prediction = last_value
                else:
                    recent = df.tail(n).reset_index(drop=True)
                    first_date = recent.iloc[0]["date"]
                    x = (recent["date"] - first_date).dt.days.values.astype(float)
                    y = recent["admissions"].values.astype(float)
                    slope, intercept = np.polyfit(x, y, 1)
                    gap_days = float((target_end_date - last_observed_date).days)
                    prediction = last_value + 0.4 * slope * gap_days
                    prediction = max(0.0, prediction)
        else:
            # Long-lag: annual analogue with fallback chain
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Fallback 1: Exact match
            exact = df[df["date"] == analogue_date]
            if len(exact) > 0:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                # Fallback 2: Closest date within ±7 days
                date_diffs = (df["date"] - analogue_date).abs()
                mask = date_diffs <= pd.Timedelta(days=7)
                candidates = df[mask]
                if len(candidates) > 0:
                    closest_idx = date_diffs[mask].idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback 3: Median of same month ±1 month in previous year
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
                        prediction = float(candidates3["admissions"].median())
                    else:
                        # Fallback 4: Median of last 52 rows
                        last52 = df.tail(52)
                        prediction = float(last52["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```