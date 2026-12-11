"""
Long-lag prior-year-weighted blend for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_date).days.
- If lag_days <= 28: prediction = last finite admissions (pure persistence).
- If lag_days > 28:
  - prior_date = target_end_date - timedelta(364)
  - Find the closest finite historical row to prior_date.
  - If its date distance is <= 21 days: py_val = its admissions, else py_val = None.
  - last_val = last finite admissions.
  - If py_val is available: prediction = 0.7 * py_val + 0.3 * last_val.
  - If py_val is not available: prediction = last_val (fallback).
- Final safety: if prediction is not finite or negative, use median of finite admissions, else 0; clamp to max(0, prediction).

Applicability: For long-lag origins (161-203 day gap), the last released observation
is from spring while the target falls in peak flu season (Nov). The prior-year
same-week value is far more seasonally informative than a spring observation.
Shifting the blend weight from 50/50 to 70/30 in favor of the prior-year value
anchors the forecast closer to the seasonally relevant level, reducing MAE on
long-lag origins.

Deviation from parent: The long-lag blend weight changes from 0.5/0.5 to 0.7/0.3
in favor of the prior-year value. The short-lag branch remains pure persistence.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter for finite admissions
        df_finite = df[df["admissions"].notna()].copy()
        df_finite = df_finite[np.isfinite(df_finite["admissions"])].reset_index(
            drop=True
        )

        if len(df_finite) == 0:
            prediction = 0.0
        else:
            last_obs_date = df_finite["date"].iloc[-1]
            last_val = float(df_finite["admissions"].iloc[-1])
            lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

            if lag_days <= 28:
                prediction = last_val
            else:
                prior_date = target_end_date - timedelta(days=364)
                # Find closest finite historical row to prior_date
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_date)).abs()
                idx = date_diffs.idxmin()
                closest_date = df_finite["date"].iloc[idx]
                distance_days = abs((closest_date.to_pydatetime() - prior_date).days)

                if distance_days <= 21:
                    py_val = float(df_finite["admissions"].iloc[idx])
                else:
                    py_val = None

                if py_val is not None:
                    prediction = 0.7 * py_val + 0.3 * last_val
                else:
                    prediction = last_val

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0:
            finite_vals = df["admissions"].dropna()
            finite_vals = finite_vals[np.isfinite(finite_vals)]
            if len(finite_vals) > 0:
                prediction = float(finite_vals.median())
            else:
                prediction = 0.0
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
