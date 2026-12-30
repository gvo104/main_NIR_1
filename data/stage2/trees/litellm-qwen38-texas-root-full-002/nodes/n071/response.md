

```python
"""
Window-median prior-year anchor for weekly Texas influenza hospital admissions.

Mechanism:
- For both short-lag and long-lag cases, the prior-year anchor is computed as
  the median of all observations within ±14 days of (target_end_date - 364 days),
  rather than a single closest observation. This reduces variance of the seasonal
  anchor across forecast origins.

- Short-lag (target within 28 days of last observation):
  - prior_target_val = window_median(df, target - 364d)
  - Compute multi-week ratios from last min(4, n) rows (unchanged from parent)
  - prediction = prior_target_val * mean_ratio
  - Fallbacks as in parent

- Long-lag (target more than 28 days beyond last observation):
  - prediction = window_median(df, target - 364d)
  - Fallback: if no rows in window, use find_closest with max_days=28,
    then median of last min(12, n) observations.

- If n == 0, prediction = 0.

Control check (n071):
- target_end_date=2024-11-16, last_date=2024-04-27, lag=203d (long-lag)
- anchor_date = 2024-11-16 - 364d = 2023-11-18
- Window ±14d: 2023-11-04 to 2023-12-02
- Contains 2023-11-18 (373) and likely adjacent weeks (2023-11-11, 2023-11-25)
- Median of window used as prediction, expected in range [300, 450]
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


def window_median(df, anchor_date, window_days=14):
    """Compute median of all observations within ±window_days of anchor_date.
    Falls back to find_closest with max_days=28, then to median of last min(12, n)."""
    if len(df) == 0:
        return None
    mask = (df["date"] - anchor_date).abs() <= pd.Timedelta(days=window_days)
    candidates = df[mask]
    if len(candidates) >= 1:
        return float(candidates["admissions"].median())
    # Fallback 1: find_closest with wider window
    val = find_closest(df, anchor_date, max_days=28)
    if val is not None:
        return val
    # Fallback 2: median of last min(12, n) observations
    k = min(12, len(df))
    return float(df["admissions"].iloc[-k:].median())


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
            # Short-lag: use window-median for prior_target_val
            prior_target_val = window_median(df, target - pd.Timedelta(days=364))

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
                mean_ratio = float(np.mean(ratios))
                if prior_target_val is not None:
                    prediction = prior_target_val * mean_ratio
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
            else:
                # Fallback: single-week ratio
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
            # Long-lag: use window-median as direct forecast
            prior_target_val = window_median(df, target - pd.Timedelta(days=364))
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