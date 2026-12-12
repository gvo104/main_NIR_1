"""
Seasonal-ratio short-lag forecast for weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag regime):
  (a) Compute prior_target_date = target_end_date - 364 days.
  (b) Find the observation closest to prior_target_date; if it is more than
      14 days away, fall back to current_recent_mean.
  (c) current_recent_mean = mean of the last min(4, n) observations.
  (d) Find the observation closest to (prior_target_date - 28 days); call its
      date the anchor. Compute py_recent_mean as the mean of all observations
      within ±14 days of that anchor date.
  (e) If py_target > 0 and py_recent_mean > 0:
         seasonal_ratio = py_target / py_recent_mean
         prediction = current_recent_mean * seasonal_ratio
      Otherwise fall back to current_recent_mean.
- If lag_days > 28 (long-lag / seasonal gap):
  Use the observation closest to (target_end_date - 364 days).
  Fallback: overall median.

Applicability: Designed to improve on OLS slope extrapolation in the short-lag
regime by anchoring the forecast to the prior-year epidemic shape. The seasonal
ratio captures whether the flu season is ramping up, peaking, or declining,
which a 3-point linear trend cannot distinguish from noise.

Deviation note: The ±14-day window for py_recent_mean is centered on the actual
observation date closest to (prior_target_date - 28 days), not on the computed
date itself. This guarantees at least one observation in the window.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # --- Short-lag: seasonal-ratio approach ---

            # (a) prior_target_date
            prior_target_date = target_end_date - timedelta(days=364)

            # (b) Find observation closest to prior_target_date
            date_diffs = (df["date"] - pd.Timestamp(prior_target_date)).abs()
            idx_py_target = date_diffs.idxmin()
            py_target_date = df["date"].iloc[idx_py_target]
            py_target = float(df["admissions"].iloc[idx_py_target])

            # Check proximity: must be within 14 days
            if (py_target_date - pd.Timestamp(prior_target_date)).days > 14:
                # Fall through to fallback
                prediction = float(df["admissions"].iloc[-min(4, n) :].mean())
            else:
                # (c) current_recent_mean
                current_recent_mean = float(df["admissions"].iloc[-min(4, n) :].mean())

                # (d) Find py_recent_anchor
                py_recent_target_date = prior_target_date - timedelta(days=28)
                date_diffs2 = (df["date"] - pd.Timestamp(py_recent_target_date)).abs()
                idx_py_recent = date_diffs2.idxmin()
                py_recent_anchor_date = df["date"].iloc[idx_py_recent]

                # All observations within ±14 days of the anchor date
                mask = (df["date"] - py_recent_anchor_date).abs() <= pd.Timedelta(
                    days=14
                )
                py_recent_values = df["admissions"].loc[mask].values
                py_recent_mean = (
                    float(py_recent_values.mean()) if len(py_recent_values) > 0 else 0.0
                )

                # (e) Compute prediction via seasonal ratio
                if py_target > 0 and py_recent_mean > 0:
                    seasonal_ratio = py_target / py_recent_mean
                    prediction = current_recent_mean * seasonal_ratio
                else:
                    # (f) Fallback
                    prediction = current_recent_mean

            prediction = max(0.0, prediction)

        else:
            # --- Long-lag: prior-year same-week ---
            target_prior_year = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - pd.Timestamp(target_prior_year)).abs()
            idx = date_diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median()) if n > 0 else 0.0
        prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
