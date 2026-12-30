

```python
"""
Multi-reference seasonal local-mean ensemble for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the 1-year analogue date (target_end_date - 364 days) and the 2-year
   analogue date (target_end_date - 728 days).
2. For each analogue date, find all history rows within a +/-14-day window and
   average their admissions to form a local seasonal reference. This smooths
   week-to-week noise compared to a single-point analogue.
3. Blend the two local references: 0.6*local_1 + 0.4*local_2 if both available.
4. Scale the seasonal reference by a damped ratio of this year's recent level
   to last year's same-period level (ref_date = last_obs_date - 364 days).
   The damped ratio = 0.5 + 0.5*(recent_mean/baseline_mean) prevents extreme
   scaling while capturing year-to-year intensity shifts.
5. prediction = seasonal_ref * damped_ratio.

Applicability: Works in both short-lag and long-lag regimes. In long-lag where
recent data is stale (up to 203 days), the seasonal position from last year is
the dominant signal, and the ratio adjustment captures whether the current season
is running stronger or weaker than the prior year. The local window averaging
reduces variance when the exact analogue date has an atypical value.

Fallbacks:
- If history has fewer than 10 rows, use the median of all observations.
- If no rows found in either analogue window, use median of all admissions as seasonal_ref.
- If baseline_mean == 0, damped ratio = 1.0.
- If prediction is not finite or negative, use median.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 10:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: 1-year analogue with local window
    analogue_date_1 = target_end_date - pd.Timedelta(days=364)
    window_1 = (df["date"] - analogue_date_1).abs() <= pd.Timedelta(days=14)
    rows_in_window_1 = df[window_1]
    if len(rows_in_window_1) > 0:
        local_1 = float(rows_in_window_1["admissions"].mean())
    else:
        local_1 = np.nan

    # Step 3: 2-year analogue with local window
    analogue_date_2 = target_end_date - pd.Timedelta(days=728)
    window_2 = (df["date"] - analogue_date_2).abs() <= pd.Timedelta(days=14)
    rows_in_window_2 = df[window_2]
    if len(rows_in_window_2) > 0:
        local_2 = float(rows_in_window_2["admissions"].mean())
    else:
        local_2 = np.nan

    # Step 4: Blend seasonal references
    if np.isfinite(local_1) and np.isfinite(local_2):
        seasonal_ref = 0.6 * local_1 + 0.4 * local_2
    elif np.isfinite(local_1):
        seasonal_ref = local_1
    elif np.isfinite(local_2):
        seasonal_ref = local_2
    else:
        seasonal_ref = float(df["admissions"].median())

    # Step 5: Compute damped level ratio
    n_recent = min(4, n_rows)
    recent_mean = float(df["admissions"].iloc[-n_recent:].mean())

    ref_date = df["date"].iloc[-1] - pd.Timedelta(days=364)
    ref_date_diffs = (df["date"] - ref_date).abs()
    n_baseline = min(4, n_rows)
    baseline_indices = ref_date_diffs.nsmallest(n_baseline).index
    baseline_mean = float(df.loc[baseline_indices, "admissions"].mean())

    if baseline_mean > 0:
        ratio = recent_mean / baseline_mean
        damped = 0.5 + 0.5 * ratio
    else:
        damped = 1.0

    # Step 6: Final prediction
    prediction = seasonal_ref * damped

    # Step 7: Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```