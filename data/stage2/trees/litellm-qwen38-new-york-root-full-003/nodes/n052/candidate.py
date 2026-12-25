"""
Recency-weighted short-lag persistence for NY influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: use weighted mean of last up to 3 weeks with recency weights.
  Weights [0.6, 0.3, 0.1] for last, second-last, third-last.
  If only 2 rows: [0.7, 0.3]. If only 1 row: that value.
- If lag_days > 28: annual analogue - find the single row in history whose date
  is closest to target_end_date - 364 days. Use that row's admissions value.
- Fallback: if history is empty, forecast = 0.0.
- Clip to nonnegative, replace nonfinite with 0.

Applicability: This improves on the parent (MAE 503.91) by weighting recent
observations more heavily in the short-lag branch. The parent used equal weights
(mean of last 3 weeks), which underweights the most recent observation. In the
flu season, the latest week often contains the most relevant signal for the
upcoming week. The long-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty
    if df.empty:
        forecast = 0.0
    else:
        # Sort by date to ensure chronological order
        df = df.sort_values("date").reset_index(drop=True)

        # Compute lag between last observation and target
        last_date = df["date"].max()
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Recency-weighted short-lag branch
            n = min(3, len(df))
            if n == 1:
                forecast = float(df["admissions"].iloc[-1])
            elif n == 2:
                forecast = 0.7 * float(df["admissions"].iloc[-1]) + 0.3 * float(
                    df["admissions"].iloc[-2]
                )
            else:
                forecast = (
                    0.6 * float(df["admissions"].iloc[-1])
                    + 0.3 * float(df["admissions"].iloc[-2])
                    + 0.1 * float(df["admissions"].iloc[-3])
                )
        else:
            # Seasonal analogue branch: single closest row to ref_date
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            idx = date_diffs.idxmin()
            forecast = float(df.loc[idx, "admissions"])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
