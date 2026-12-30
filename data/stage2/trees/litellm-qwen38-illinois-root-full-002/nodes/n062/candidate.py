"""
Single-week ratio with low-count guard for short-lag analogue forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute analogue_date = target_end_date - 365 days. Find A = closest history row to analogue_date within 42 days.
3. If A is None: prediction = last_obs_value.
4. Compute target_lag = (target_end_date - last_obs_date).days.
5. If target_lag <= 56:
   (a) If last_obs_value >= 10: find B = closest row to (last_obs_date - 365) within 42 days.
       If B > 0: ratio = last_obs_value / B clamped to [0.2, 5.0]; prediction = A * ratio.
       Else: prediction = A.
   (b) If last_obs_value < 10: compute ratios for the last 2 observations (each vs its own
       analogue within 42 days). If >= 1 valid ratio (denom > 0): prediction = A * mean(valid_ratios)
       clamped to [0, inf]. Else: prediction = A.
6. If target_lag > 56: prediction = A (no ratio correction; too far from last observation).
7. Clamp prediction to max(0, pred); ensure finite.
8. Write to ./working/prediction.json.

Rationale: The parent's 3-week equal-weight averaging dilutes the most recent YoY ratio signal
during rapid seasonal transitions (ramping up or down), pulling the estimate toward earlier,
less representative ratios. Using only the most recent ratio recovers n014-level accuracy while
adding a 2-week fallback guard for very low-count weeks where a single ratio would be noisy.

Control check (sample n062):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- last_obs_value = 34 >= 10, so single-week ratio path is taken.
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B: analogue of 2024-11-09 -> 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- prediction = 102 * (34/54) ≈ 64.22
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
        # Step 3: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 4: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 5: Short-lag case
            if last_obs_value >= 10:
                # Step 5a: Single-week ratio
                last_analogue_date = last_obs_date - pd.Timedelta(days=365)
                B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
                if B is not None and B > 0:
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
            else:
                # Step 5b: Low-count guard - use last 2 observations
                last_2 = df.tail(2)
                ratios = []
                for i in range(len(last_2)):
                    di = last_2["date"].iloc[i]
                    vi = float(last_2["admissions"].iloc[i])
                    di_analogue_date = di - pd.Timedelta(days=365)
                    Bi, Bi_diff = find_closest_analogue(
                        df, di_analogue_date, max_days=42
                    )
                    if Bi is not None and Bi > 0:
                        ri = vi / Bi
                        ratios.append(ri)

                if len(ratios) >= 1:
                    ratio = float(np.mean(ratios))
                    ratio = float(np.clip(ratio, 0.0, np.inf))
                    prediction = A * ratio
                else:
                    prediction = A
        else:
            # Step 6: target_lag > 56, no ratio correction
            prediction = A

    # Step 7: Clamp and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 8: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
