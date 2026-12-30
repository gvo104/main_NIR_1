"""
Exponentially-weighted level with seasonal position ratio for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending.
2. If fewer than 10 rows, write median of admissions as prediction and exit.
3. Estimate current_level via exponential weighted average of all admissions with half-life = 28 days.
   Weight for observation i: w_i = 0.5^((last_date - date_i).days / 28).
   current_level = sum(w_i * admissions_i) / sum(w_i).
4. Estimate seasonal position ratio:
   a. target_analogue_date = target_end_date - 364 days. Find the history row closest to this date (within 21 days). Call its value target_seasonal.
   b. current_analogue_date = last_obs_date - 364 days. Find the history row closest to this date (within 21 days). Call its value current_seasonal.
   c. If both found and current_seasonal > 0: seasonal_ratio = target_seasonal / current_seasonal.
   d. If current_seasonal == 0 or not found: seasonal_ratio = 1.0.
   e. Cap seasonal_ratio at [0.2, 5.0] to prevent extreme values.
5. prediction = current_level * seasonal_ratio.
6. Fallback: if prediction is not finite or negative, use median of all admissions.
7. Write {"prediction": float(prediction)} to ./working/prediction.json.

Applicability: This approach captures both the current trajectory (via EWMA) and the expected seasonal shift
(via the ratio of target season level to current season level from prior years). Unlike the parent's damped
ratio approach which under-corrects in strong seasonal transitions (e.g., April-to-November), this method
directly scales the current level by the full seasonal ratio, providing better correction when the seasonal
position changes dramatically.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Step 1: Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Step 2: Fallback for insufficient history
    if n_rows < 10:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 3: Estimate current_level via EWMA with half-life = 28 days
    last_date = df["date"].iloc[-1]
    dates = df["date"].values
    admissions = df["admissions"].values.astype(float)

    # Compute weights: w_i = 0.5^((last_date - date_i).days / 28)
    time_diffs = (last_date - pd.Series(dates)).dt.days.values.astype(float)
    weights = 0.5 ** (time_diffs / 28.0)
    current_level = float(np.sum(weights * admissions) / np.sum(weights))

    # Step 4: Estimate seasonal position ratio
    # a. target_analogue_date = target_end_date - 364 days
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    target_diffs = (df["date"] - target_analogue_date).abs()
    target_idx = target_diffs.idxmin()
    target_diff_days = target_diffs[target_idx]

    if target_diff_days <= pd.Timedelta(days=21):
        target_seasonal = float(df.loc[target_idx, "admissions"])
    else:
        target_seasonal = None

    # b. current_analogue_date = last_obs_date - 364 days
    current_analogue_date = last_date - pd.Timedelta(days=364)
    current_diffs = (df["date"] - current_analogue_date).abs()
    current_idx = current_diffs.idxmin()
    current_diff_days = current_diffs[current_idx]

    if current_diff_days <= pd.Timedelta(days=21):
        current_seasonal = float(df.loc[current_idx, "admissions"])
    else:
        current_seasonal = None

    # c/d. Compute seasonal ratio
    if (
        target_seasonal is not None
        and current_seasonal is not None
        and current_seasonal > 0
    ):
        seasonal_ratio = target_seasonal / current_seasonal
    else:
        seasonal_ratio = 1.0

    # e. Cap seasonal_ratio
    seasonal_ratio = max(0.2, min(5.0, seasonal_ratio))

    # Step 5: prediction
    prediction = current_level * seasonal_ratio

    # Step 6: Fallback
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 7: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
