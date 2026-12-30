

```python
"""
Geometric mean of last 2 ratios for short-lag seasonal-ratio forecast.

Mechanism:
- Short-lag (target within 28 days of last observation): Compute the
  prior-year target value (target_end_date - 364 days, closest observation
  within 14 days). Then iterate over the last min(2, n) rows. For each row,
  compute its 52-week-prior date (row_date - 364 days) and find the closest
  observation within 14 days. If the prior value exists and > 0, record
  ratio = row_val / prior_val. If at least 1 valid ratio exists, compute
  geo_mean = exp(mean(log(ratios))) and prediction = prior_target_val * geo_mean.
  If prior_target_val is None, fall back to median of last min(12, n) observations.
  If prior_target_val exists but no valid ratios, use prior_target_val directly.

- Long-lag (target more than 28 days beyond last observation): Use the
  52-week-prior target value directly, fallback to median of last min(12, n).

Deviation from parent: Replaces the 4-week arithmetic mean of ratios with
the geometric mean of only the last 2 valid ratios, preserving the recency
signal while adding minimal smoothing.

Control check (n034-d000):
- last_date=2024-11-09, last_val=182, target_end_date=2024-11-23, lag=14d
- prior_target = 2024-11-23 - 364d = 2023-11-25 -> closest obs 2023-11-25 -> 534
- Last 2 rows: 2024-11-02(95), 2024-11-09(182)
- For 2024-11-09: prior_date = 2023-11-11 -> closest obs 2023-11-11 -> 427
  ratio = 182/427 ≈ 0.426
- For 2024-11-02: prior_date = 2023-11-04 -> closest obs within 14 days
  ratio = 95/prior (expected ~0.40-0.45)
- geo_mean ≈ 0.40-0.45, prediction = 534 * geo_mean, expected in [190, 280]
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Ties broken by earliest date. Returns admissions value (float) or None."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff.days > max_days:
        return None
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    diffs = (candidates["date"] - target_date).abs()
    min_diff_val = diffs.min()
    tied = candidates[diffs == min_diff_val]
    if len(tied) > 1:
        tied = tied.sort_values("date")
    return float(tied["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= cutoff].sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))

            # Geometric mean of last min(2, n) ratios
            k = min(2, n)
            recent = df.iloc[-k:]
            ratios = []

            for i in range(len(recent)):
                row_date = recent["date"].iloc[i]
                row_val = float(recent["admissions"].iloc[i])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = find_closest(df, prior_date)
                if prior_val is not None and prior_val > 0:
                    ratios.append(row_val / prior_val)

            if len(ratios) >= 1 and prior_target_val is not None:
                geo_mean = float(np.exp(np.mean(np.log(ratios))))
                prediction = prior_target_val * geo_mean
            elif prior_target_val is not None:
                # No valid ratios, use prior-year target directly
                prediction = prior_target_val
            else:
                # prior_target_val is None, fallback to median
                k2 = min(12, n)
                prediction = float(df["admissions"].iloc[-k2:].median())
        else:
            # Long-lag: use prior-year target directly
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))
            if prior_target_val is not None:
                prediction = prior_target_val
            else:
                k2 = min(12, n)
                prediction = float(df["admissions"].iloc[-k2:].median())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```