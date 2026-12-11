"""
Long-lag prior-year dominant blend for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28 (short-lag branch, unchanged from parent):
  - prior_target = target_end_date - 364 days
  - Find all finite historical rows within 14 days of prior_target.
  - If one or more exist: py_val = mean of their admissions.
  - If py_val available: prediction = 0.8 * last_val + 0.2 * py_val.
  - If no prior-year row within 14 days: prediction = last_val (persistence fallback).
- If lag_days > 28 (long-lag branch, modified per direction n040-d001):
  - prior_date = target_end_date - 364 days
  - Find closest finite historical row to prior_date within 21 days.
  - If found: py_val = its admissions.
  - prediction = 0.7 * py_val + 0.3 * last_val.
  - If no prior-year row within 21 days: prediction = last_val (persistence fallback).
- Final safety: clamp to max(0, prediction); if not finite, use median of finite admissions or 0.

Applicability: For long-lag origins (161-203 day gap), the last observation is from
spring (end of flu season) while the target is in peak November. The spring value is
from a different seasonal context and is a poor level indicator. Increasing the weight
on the prior-year same-week value from 0.5 to 0.7 should reduce error on these origins
by anchoring more strongly to the directly comparable seasonal observation.

Check trace: target_end_date=2024-11-16, last_obs=2024-04-27 (151),
prior_date=2023-11-18 (360), distance=0 days.
prediction = 0.7*360 + 0.3*151 = 252.0 + 45.3 = 297.3. Confirmed.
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
                # Short-lag branch: damped seasonal nudge (unchanged from parent)
                prior_target = target_end_date - timedelta(days=364)
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_target)).abs()
                mask = date_diffs <= pd.Timedelta(days=14)
                candidates = df_finite[mask]

                if len(candidates) > 0:
                    py_val = float(candidates["admissions"].mean())
                    prediction = 0.8 * last_val + 0.2 * py_val
                else:
                    prediction = last_val
            else:
                # Long-lag branch: prior-year dominant blend (0.7/0.3)
                prior_date = target_end_date - timedelta(days=364)
                date_diffs = (df_finite["date"] - pd.Timestamp(prior_date)).abs()
                idx = date_diffs.idxmin()
                closest_date = df_finite["date"].iloc[idx]
                distance_days = abs((closest_date.to_pydatetime() - prior_date).days)

                if distance_days <= 21:
                    py_val = float(df_finite["admissions"].iloc[idx])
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
