```python
"""
Multiplicative seasonal ratio for short-lag one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag):
  1. Set last to the last finite nonnegative admission; if unavailable, use median of last up to 3 finite nonnegative values, else 0.
  2. Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days.
  3. Find closest observation to each date within 7 days.
  4. If either match is missing, nonfinite, or prior_base_val <= 0, prediction = last.
  5. Otherwise compute ratio = prior_target_val / prior_base_val, seasonal_factor = 1.0 + 0.25 * (ratio - 1.0), clip seasonal_factor to [0.75, 1.50].
  6. prediction = last * seasonal_factor, clamped to finite nonnegative.

- If lag_days > 28 (long-lag / seasonal gap):
  Conservative contemporaneous seasonal index (unchanged from parent).

Rationale:
  The parent adds 0.25*(prior_target - prior_base) as an absolute delta. When the current
  season's baseline differs substantially from the prior year, an absolute delta may be
  poorly calibrated. A ratio-based (proportional) adjustment scales the seasonal change
  relative to the current level, adapting to the season's actual intensity.

Control trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- last = 142
- prior_target_date = 2023-11-25, closest obs within 7d = 2023-11-25 (459)
- prior_base_date = 2023-11-11, closest obs within 7d = 2023-11-11 (231)
- ratio = 459 / 231 ≈ 1.987
- seasonal_factor = 1.0 + 0.25 * (1.987 - 1.0) = 1.0 + 0.2468 ≈ 1.2468
- clipped to [0.75, 1.50] → 1.2468
- prediction = 142 * 1.2468 ≈ 177.0
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=7):
    """Find the closest observation to target_date within max_days.
    Returns the value (float) if found and > 0, else None."""
    target_ts = pd.Timestamp(target_date)
    date_diffs = (df["date"] - target_ts).abs()
    idx = date_diffs.idxmin()
    min_diff_days = int(date_diffs.loc[idx].days)
    if min_diff_days <= max_days:
        val = df["admissions"].iloc[idx]
        if np.isfinite(val) and val > 0:
            return float(val)
    return None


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
            # Short-lag: multiplicative seasonal ratio
            # Set last to the last finite nonnegative admission
            last_val = df["admissions"].iloc[-1]
            if np.isfinite(last_val) and last_val >= 0:
                last = float(last_val)
            else:
                # Fallback: median of last up to 3 finite nonnegative values
                recent = df["admissions"].iloc[-3:]
                valid = recent[np.isfinite(recent.values) & (recent.values >= 0)]
                if len(valid) > 0:
                    last = float(valid.median())
                else:
                    last = 0.0

            # Compute prior dates
            prior_target_date = target_end_date - timedelta(days=364)
            prior_base_date = target_end_date - timedelta(days=378)

            # Find closest observations within 7 days
            pt_val = find_closest_obs(df, prior_target_date, max_days=7)
            pb_val = find_closest_obs(df, prior_base_date, max_days=7)

            if pt_val is None or pb_val is None or pb_val <= 0:
                prediction = last
            else:
                ratio = pt_val / pb_val
                seasonal_factor = 1.0 + 0.25 * (ratio - 1.0)
                seasonal_factor = max(0.75, min(1.50, seasonal_factor))
                prediction = last * seasonal_factor

            # Clamp to finite nonnegative
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
            prediction = max(0.0, float(prediction))

        else:
            # Long-lag branch: conservative contemporaneous seasonal index (unchanged from parent)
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
                k = min(4, n)
                current_window = df.iloc[-k:]
                current_dates = current_window["date"].values
                current_vals = current_window["admissions"].values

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

            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
            prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```