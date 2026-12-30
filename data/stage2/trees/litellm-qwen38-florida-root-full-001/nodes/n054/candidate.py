"""
Variance-adaptive blend weight for short-lag seasonal analogue forecasting
of weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json (target_end_date) and history.csv (date, admissions).
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. Compute persistence = last observed admissions value.
4. Compute the annual analogue date: target_end_date - 364 days (52 weeks, preserves day-of-week).
5. Find all rows within 14 days of analogue_date:
   - If >= 1 row: analogue_value = mean of their admissions.
   - If 0 rows within 14 days but some within 21 days: use the closest row.
   - If 0 rows within 21 days: fallback to persistence.
6. Blend based on lag:
   - Short lag (<= 28 days): compute CV of the last min(4, n_rows) observations.
     weight_persistence = 0.8 - 0.4 * min(cv, 1.0), ranging from 0.8 (cv=0) to 0.4 (cv>=1).
     prediction = weight_persistence * persistence + (1 - weight_persistence) * analogue_value.
   - Long lag (> 28 days): fixed 0.3 * persistence + 0.7 * analogue (parent logic).
7. Clip to 0.0, check finiteness, write output.

Rationale: When recent admissions are highly volatile (high CV), the persistence
component (last value) is unreliable as a predictor of the next week. Shifting
weight toward the seasonal analogue in these cases should reduce MAE on short-lag
origins where the parent uses a fixed 0.7/0.3 split.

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
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 2: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 3: Annual analogue date (364 days = 52 weeks, preserves day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Step 4: Find all rows within 14 days of analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_14_indices = df.index[within_14].tolist()

    if len(window_14_indices) >= 1:
        # Use mean of all rows within the 14-day window
        analogue_value = float(df.loc[window_14_indices, "admissions"].mean())
    else:
        # No rows within 14 days; check within 21 days
        within_21 = date_diffs <= pd.Timedelta(days=21)
        window_21_indices = df.index[within_21].tolist()

        if len(window_21_indices) == 0:
            # No row close enough, use persistence
            prediction = persistence
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return
        else:
            # Use the closest row within 21 days
            min_diff_idx = int(date_diffs.idxmin())
            analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Step 5: Blend based on lag
    if lag_days <= 28:
        # Short-lag path: variance-adaptive weight
        # Take the last min(4, n_rows) observations
        n_cv = min(4, n_rows)
        recent_values = df["admissions"].iloc[-n_cv].values.astype(float)

        if n_cv < 2 or np.std(recent_values) == 0:
            cv = 0.0
        else:
            mean_val = np.mean(recent_values)
            std_val = np.std(recent_values)
            cv = std_val / max(mean_val, 1.0)

        weight_persistence = 0.8 - 0.4 * min(cv, 1.0)
        prediction = (
            weight_persistence * persistence
            + (1.0 - weight_persistence) * analogue_value
        )
    else:
        # Long-lag path: parent's fixed blend
        prediction = 0.3 * persistence + 0.7 * analogue_value

    # Step 6: Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
