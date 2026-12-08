```python
#!/usr/bin/env python3
"""
Long-lag full-season intensity ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
- Long-lag regime (target_lag_days > 14):
  1. Find the target's annual analogue: row closest to target_end_date - 364 days -> A.
  2. Define season window: rows from A_date to min(last_date, A_date + 210 days).
  3. For each season row y, find the nearest row x to y.date - 364 days within 7 days.
     If x.admissions > 0, compute ratio = y.admissions / x.admissions.
  4. If at least 3 valid ratios exist: R = median(ratios), clip R to [0.5, 2.0],
     prediction = A * R.
     Otherwise: prediction = A (if A > 0), else median of last 52 values,
     else median of all values.
- For n_rows < 55 in long-lag: use A if found and > 0, else median of all values.
- Zero rows: 0.0. One row: that value.

This improves on the parent by using the full season of available observations
to compute the year-over-year intensity ratio, rather than only the last 4 rows.
This captures the full-season intensity pattern rather than a short terminal tail.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: full-season intensity ratio
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A_date = df.loc[target_analogue_idx, "date"]
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: Define season window
                season_end = min(last_observed_date, A_date + pd.Timedelta(days=210))
                season_mask = (df["date"] >= A_date) & (df["date"] <= season_end)
                season_rows = df[season_mask]

                # Step 3: For each season row, find its annual analogue within 7 days
                ratios = []
                for _, row in season_rows.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    # Check if within 7 days
                    if date_diffs[analogue_idx] <= pd.Timedelta(days=7):
                        analogue_value = float(df.loc[analogue_idx, "admissions"])
                        if analogue_value > 0:
                            ratios.append(obs_value / analogue_value)

                # Step 4: Compute prediction
                if len(ratios) >= 3:
                    R = float(np.median(ratios))
                    R = max(0.5, min(2.0, R))
                    prediction = A * R
                else:
                    if A > 0:
                        prediction = A
                    else:
                        if n_rows >= 52:
                            prediction = float(df["admissions"].iloc[-52:].median())
                        else:
                            prediction = float(df["admissions"].median())
            else:
                # n_rows < 55: use A if found and > 0, else median of all values
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])
                if A > 0:
                    prediction = A
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```