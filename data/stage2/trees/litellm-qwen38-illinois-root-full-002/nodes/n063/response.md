

```python
"""
Local trend base with single-week ratio for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. analogue_date = target_end_date - 365 days.
3. Select all history rows with |date - analogue_date| <= 14 days.
4. If >= 2 such rows: fit OLS linear regression (x = days from analogue_date, y = admissions);
   A_trend = predicted value at x=0 (the analogue date).
   If < 2 such rows: find closest row within 42 days of analogue_date; A_trend = that row's value.
5. If A_trend is None (no row within 42 days): prediction = last_obs_value.
6. Compute target_lag = (target_end_date - last_obs_date).days.
7. If target_lag <= 56: find B = closest row to (last_obs_date - 365) within 42 days;
   if B > 0, ratio = last_obs_value / B clamped to [0.2, 5.0]; prediction = A_trend * ratio;
   else prediction = A_trend.
8. If target_lag > 56: prediction = A_trend.
9. Clamp to max(0, pred); ensure finite.
10. Write to ./working/prediction.json.

Rationale: When last year's season was changing rapidly around the target's analogue date,
a single point may misrepresent the true value at that exact date. Fitting a local linear
trend captures the shape of last year's trajectory and evaluates it at the exact analogue
date, providing a more accurate base for the year-over-year ratio adjustment.

Deviation from parent: The parent uses a single closest-point analogue A and averages
ratios over the last 3 weeks. This direction replaces A with a local OLS trend evaluation
and uses only the single-week ratio (last obs / its analogue), which is simpler and
directly addresses the rapid-change scenario.

Control check (sample n063):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- analogue_date = 2023-11-23
- Rows within ±14 days: 2023-11-11 (x=-12, y=54), 2023-11-25 (x=+2, y=102)
- OLS slope = 48/14 ≈ 3.429, intercept at x=0 ≈ 95.14
- B: closest to 2023-11-09 is 2023-11-11 (54), ratio = 34/54 ≈ 0.630
- prediction = 95.14 * 0.630 ≈ 59.9 (vs parent's 102 * 0.630 ≈ 64.2)
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 2: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)

    # Step 3: Select rows within ±14 days of analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)
    local_df = df[mask].copy()

    # Step 4: Fit OLS or fallback
    if len(local_df) >= 2:
        # x = days from analogue_date, y = admissions
        x = (local_df["date"] - analogue_date).dt.days.astype(float).values
        y = local_df["admissions"].astype(float).values
        # OLS: y = slope * x + intercept
        slope, intercept = np.polyfit(x, y, 1)
        A_trend = float(intercept)  # value at x=0
    else:
        # < 2 rows within ±14 days: find closest within 42 days
        A_trend, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    # Step 5: If A_trend is None, fallback
    if A_trend is None:
        prediction = last_obs_value
    else:
        # Step 6: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 7: Single-week ratio
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
            if B is not None and B > 0:
                ratio = last_obs_value / B
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A_trend * ratio
            else:
                prediction = A_trend
        else:
            # Step 8: target_lag > 56
            prediction = A_trend

    # Step 9: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 10: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```