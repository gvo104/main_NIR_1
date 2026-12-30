

```python
#!/usr/bin/env python3
"""
Aligned one-week seasonal ratio for short-lag origins in weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Filter rows to date <= issue_date, sort by date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 100 (long-lag regime):
   - Use direct 52-week analogue: d0 = target_end_date - 364 days.
   - prediction = find_value_at_date(d0, 14 days), fallback to mean of last 3.
4. If lag_days <= 100 (short-lag regime):
   - d0 = target_end_date - 364 days.
   - base = find_value_at_date(d0, 14 days) -- last year's value at the target week.
   - recent = last observed admissions.
   - aligned_denom_date = last_observed_date - 364 days -- last year's value at the
     actual latest observation's own calendar week.
   - denom = find_value_at_date(aligned_denom_date, 14 days).
   - If base is missing: prediction = mean of last 3, or 0 if none.
   - If denom is missing, denom <= 0, or base/denom nonfinite: prediction = base (if available),
     else mean of last 3.
   - Otherwise: ratio = base / denom, clip to [0.25, 4.0], prediction = recent * clipped_ratio.
5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Key deviation from parent: In the short-lag branch, the denominator is aligned to the
actual last observed date minus 364 days (rather than d0 - 28). For a 14-day lag, this
yields last year's value at the week corresponding to the actual latest observation
(e.g., 2023-11-11 when last obs is 2024-11-09), producing the correct one-week seasonal
increment from that week to the target week (2023-11-25), rather than a two-week step.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag_days: how far the last observation is from the target
        last_observed_date = df["date"].iloc[-1]
        lag_days = (pd.Timestamp(target_end_date) - last_observed_date).days

        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        if lag_days > 100:
            # Long-lag regime: use direct 52-week analogue
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            if val_d0 is not None:
                prediction = val_d0
            else:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Short-lag regime: aligned one-week seasonal ratio
            base = find_value_at_date(df, d0, max_diff_days=14)
            recent = float(df["admissions"].iloc[-1])

            # Aligned denominator: last year's value at the actual last observed week
            aligned_denom_date = last_observed_date - pd.Timedelta(days=364)
            denom = find_value_at_date(df, aligned_denom_date, max_diff_days=14)

            if base is None:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())
            elif denom is None or denom <= 0 or not math.isfinite(base / denom):
                # Fallback: use base directly
                prediction = base
            else:
                ratio = base / denom
                clipped_ratio = max(0.25, min(4.0, ratio))
                prediction = recent * clipped_ratio

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```