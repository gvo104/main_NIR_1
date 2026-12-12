"""
Conservative contemporaneous seasonal index for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days (preserves day-of-week).
  2. Find the closest history date within 21 days -> py_target_val.
  3. If none or py_target_val <= 0, fallback to overall median (if finite positive),
     else last obs (if finite nonnegative), else 0.
  4. Form current_window = last min(4, n) observations.
  5. Form prior_window = all observations within 21 days of each (current_window_date - 364d).
  6. If len(current_window) >= 4, len(prior_window) >= 4,
     median(prior_window) > 0, and median(current_window) > 0:
         raw = median(current_window) / median(prior_window)
         adj = 1 + 0.25 * (raw - 1)
         adj = clip(adj, 0.75, 1.25)
         prediction = py_target_val * adj
  7. If any prerequisite fails, prediction = py_target_val.
  8. Clamp to finite nonnegative.

Key difference from parent: Instead of using a +/-182-day window around prior_target_date and the
overall history median (which mixes unrelated seasons and can produce unstable long-lag forecasts),
this uses the contemporaneous ratio between the current recent weeks and their prior-year same-calendar
counterparts. The 0.25 shrinkage factor and [0.75, 1.25] clip make the adjustment conservative,
preserving the seasonal anchor while incorporating current-season level information.

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs = 360 -> py_target_val = 360
- current_window = last 4: [150, 178, 154, 151], median = 152.5
- prior_window dates: 2023-04-07, 2023-04-14, 2023-04-21, 2023-04-28 (each +/- 21d)
  Union covers ~2023-03-17 to 2023-05-19, contains >= 4 observations (e.g., 2023-04-29=26)
- prior_median > 0, cur_median > 0 -> raw = 152.5 / prior_median
- adj = 1 + 0.25*(raw-1), clipped to [0.75, 1.25]
- prediction = 360 * adj, in [270, 450]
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
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: mean of last min(4, n) observations
            k = min(4, n)
            prediction = float(df["admissions"].iloc[-k:].mean())
            if not np.isfinite(prediction) or prediction < 0:
                prediction = float(df["admissions"].iloc[-1])
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
        else:
            # Long-lag branch: conservative contemporaneous seasonal index
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_val = float(df["admissions"].iloc[idx])
            else:
                py_target_val = None

            if py_target_val is None or py_target_val <= 0:
                # Fallback chain
                overall_median = float(df["admissions"].median())
                if np.isfinite(overall_median) and overall_median > 0:
                    prediction = overall_median
                else:
                    last_val = float(df["admissions"].iloc[-1])
                    if np.isfinite(last_val) and last_val >= 0:
                        prediction = last_val
                    else:
                        prediction = 0.0
            else:
                # Form current_window: last min(4, n) observations
                k = min(4, n)
                current_window = df.iloc[-k:]
                current_dates = current_window["date"].values
                current_vals = current_window["admissions"].values

                # Form prior_window: all observations within 21 days of each
                # (current_window_date - 364d)
                prior_mask = pd.Series(False, index=df.index)
                for cd in current_dates:
                    cd_ts = pd.Timestamp(cd)
                    prior_date = cd_ts - pd.Timedelta(days=364)
                    lo = prior_date - pd.Timedelta(days=21)
                    hi = prior_date + pd.Timedelta(days=21)
                    mask = (df["date"] >= lo) & (df["date"] <= hi)
                    prior_mask = prior_mask | mask

                prior_window = df.loc[prior_mask, "admissions"]

                cur_median = float(np.median(current_vals))
                prior_median = (
                    float(prior_window.median()) if len(prior_window) > 0 else 0.0
                )

                if (
                    len(current_window) >= 4
                    and len(prior_window) >= 4
                    and prior_median > 0
                    and cur_median > 0
                ):
                    raw = cur_median / prior_median
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_val * adj
                else:
                    prediction = py_target_val

            # Clamp to finite nonnegative
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
            prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
