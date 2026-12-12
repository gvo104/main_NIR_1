```python
"""
Recency-weighted base with prior-year delta for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag):
  1. Take the last min(4, n) observations. If n >= 4, apply weights [0.1, 0.2, 0.3, 0.4]
     (oldest to newest) to compute base. If n < 4, use equal weights on available observations.
     If all values are non-finite or negative, base = 0.
  2. Compute prior_target_date = target_end_date - 364 days, prior_base_date = target_end_date - 378 days.
  3. Find closest observation to each date within 7 days.
  4. If either is missing, nonfinite, or <= 0, prediction = base.
  5. Otherwise seasonal_add = 0.25 * (prior_target_val - prior_base_val), clipped to [-100, 100].
  6. prediction = base + seasonal_add, clamped to finite nonnegative.

- If lag_days > 28 (long-lag / seasonal gap):
  Conservative contemporaneous seasonal index (unchanged from parent).

Control trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- Last 4 observations: 70, 130, 89, 142
- base = 0.1*70 + 0.2*130 + 0.3*89 + 0.4*142 = 116.5
- prior_target_date = 2023-11-23, closest obs within 7d = 2023-11-25 (459)
- prior_base_date = 2023-11-09, closest obs within 7d = 2023-11-11 (231)
- seasonal_add = 0.25 * (459 - 231) = 57.0, within [-100, 100]
- prediction = 116.5 + 57.0 = 173.5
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


def compute_weighted_base(df, n):
    """Compute recency-weighted average of the last min(4, n) observations.
    Weights [0.1, 0.2, 0.3, 0.4] (oldest to newest) if n >= 4.
    Equal weights if n < 4. Returns 0.0 if all values are non-finite or negative."""
    k = min(4, n)
    recent_vals = df["admissions"].iloc[-k:].values.astype(float)

    # Check if all values are non-finite or negative
    valid_mask = np.isfinite(recent_vals) & (recent_vals >= 0)
    if not valid_mask.any():
        return 0.0

    if k >= 4:
        weights = np.array([0.1, 0.2, 0.3, 0.4])
    else:
        weights = np.ones(k) / k

    # For simplicity, if any value in the window is non-finite or negative,
    # we still use the weights but treat invalid as 0 contribution
    # Actually, per the spec: "If all values are non-finite or negative, base = 0."
    # We handle the mixed case by using the weighted average of valid values only.
    # But the spec says to apply weights to the last min(4,n) observations.
    # Let's be faithful: apply weights to all, but if a value is invalid, treat as 0.
    # Actually re-reading: "If all values are non-finite or negative, base = 0."
    # This implies if SOME are valid, we still compute. Let's use the weighted
    # average where invalid values contribute 0.
    safe_vals = np.where(valid_mask, recent_vals, 0.0)
    base = float(np.dot(weights, safe_vals))

    if not np.isfinite(base) or base < 0:
        return 0.0
    return base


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
            # Short-lag: recency-weighted base + prior-year 14-day seasonal delta
            base = compute_weighted_base(df, n)

            # Compute prior dates
            prior_target_date = target_end_date - timedelta(days=364)
            prior_base_date = target_end_date - timedelta(days=378)

            # Find closest observations within 7 days
            pt_val = find_closest_obs(df, prior_target_date, max_days=7)
            pb_val = find_closest_obs(df, prior_base_date, max_days=7)

            if pt_val is None or pb_val is None:
                prediction = base
            else:
                seasonal_add = 0.25 * (pt_val - pb_val)
                seasonal_add = max(-100.0, min(100.0, seasonal_add))
                prediction = base + seasonal_add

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