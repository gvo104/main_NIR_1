

```python
"""
Multi-week ratio averaging for short-lag analogue forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute target_lag = (target_end_date - last_obs_date).days.
2. Find A = closest history value to (target_end_date - 365 days) within 42 days.
3. If target_lag <= 56:
   a. For each of the last 3 observations (dates d1, d2, d3 with values v1, v2, v3),
      find its analogue (di - 365 days, closest within 42 days) with value Bi.
   b. Compute ratios ri = vi / Bi for each i where Bi > 0.
   c. If at least 2 valid ratios exist, ratio = mean(valid ratios), clamped to [0.2, 5.0].
      Prediction = A * ratio.
   d. If fewer than 2 valid ratios, fall back to parent's single-week ratio logic.
4. If target_lag > 56: prediction = A (no ratio correction; different season).
5. Fallback: if A is None, use last_obs_value.
6. Clamp to max(0, prediction); ensure finite.

Rationale: Averaging the year-over-year ratio over the last 3 weeks instead of using only
the last week's ratio reduces noise in the scaling factor, particularly when individual
weekly counts are low (e.g., 2, 1, 5 in early October). This produces a more stable
estimate of seasonal intensity drift, reducing MAE on short-lag origins.

Control check (sample n014):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- Last 3 obs: 2024-10-26(12), 2024-11-02(27), 2024-11-09(34)
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B1: analogue of 2024-10-26 -> 2023-10-26, closest in history
- B2: analogue of 2024-11-02 -> 2023-11-02, closest in history
- B3: analogue of 2024-11-09 -> 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- ratios = [12/B1, 27/B2, 34/54], prediction = 102 * mean(ratios)
- This differs from parent's 102*(34/54)≈64.2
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
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Step 5: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 3: Multi-week ratio averaging
            last_3 = df.tail(3)
            ratios = []
            for i in range(len(last_3)):
                di = last_3["date"].iloc[i]
                vi = float(last_3["admissions"].iloc[i])
                di_analogue_date = di - pd.Timedelta(days=365)
                Bi, Bi_diff = find_closest_analogue(df, di_analogue_date, max_days=42)
                if Bi is not None and Bi > 0:
                    ri = vi / Bi
                    ratios.append(ri)

            if len(ratios) >= 2:
                # Step 3c: Average the ratios
                ratio = float(np.mean(ratios))
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                # Step 3d: Fall back to parent's single-week logic
                last_analogue_date = last_obs_date - pd.Timedelta(days=365)
                B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
                if B is not None and B > 0:
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
        else:
            # Step 4: target_lag > 56, no ratio correction
            prediction = A

    # Step 6: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```