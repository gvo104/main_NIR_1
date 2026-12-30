

```python
"""
Multi-week ratio averaging for short-lag seasonal-ratio forecast.

Mechanism:
- Short-lag (target within 28 days of last observation): Instead of using a
  single ratio from the last observation, iterate over the last min(4, n) rows.
  For each row, compute its 52-week-prior date (row_date - 364 days) and find
  the closest observation within 14 days. If both the current value and the
  prior value exist and the prior value > 0, record the ratio current/prior.
  Compute the arithmetic mean of all valid ratios. Multiply this mean ratio by
  the prior-year target value (find_closest at target - 52 weeks).

  Fallbacks:
  - If fewer than 2 valid ratios are found, fall back to the parent's
    single-week ratio (prior_target_val * last_val / prior_anchor_val).
  - If no valid ratios, use prior_target_val directly.
  - If prior_target_val is None, use median of last min(12, n) observations.
  - If n == 0, prediction = 0.

- Long-lag (target more than 28 days beyond last observation): Use the
  52-week-prior target value directly.

Control check (n034):
- last_date=2024-11-09, last_val=182, target_end_date=2024-11-23, lag=14d
- prior_target = 2024-11-23 - 364d = 2023-11-25 -> closest obs 2023-11-25 -> 534
- Last 4 rows: 2024-10-19(46), 2024-10-26(63), 2024-11-02(95), 2024-11-09(182)
- For 2024-11-09: prior_date = 2023-11-11 -> closest obs 2023-11-11 -> 427
  ratio = 182/427 ≈ 0.426
- If at least 2 valid ratios found, prediction = 534 * mean(ratios)
- Expected prediction in range [150, 350]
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

            # Multi-week ratio averaging over last min(4, n) rows
            k = min(4, n)
            recent = df.iloc[-k:]
            ratios = []

            for i in range(len(recent)):
                row_date = recent["date"].iloc[i]
                row_val = float(recent["admissions"].iloc[i])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = find_closest(df, prior_date)
                if prior_val is not None and prior_val > 0:
                    ratios.append(row_val / prior_val)

            if len(ratios) >= 2:
                # Main mechanism: mean of multi-week ratios
                mean_ratio = float(np.mean(ratios))
                if prior_target_val is not None:
                    prediction = prior_target_val * mean_ratio
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
            else:
                # Fallback: parent's single-week ratio
                prior_anchor_val = find_closest(df, last_date - pd.Timedelta(days=364))
                if prior_target_val is not None:
                    if prior_anchor_val is not None and prior_anchor_val > 0:
                        prediction = prior_target_val * last_val / prior_anchor_val
                    else:
                        prediction = prior_target_val
                else:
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