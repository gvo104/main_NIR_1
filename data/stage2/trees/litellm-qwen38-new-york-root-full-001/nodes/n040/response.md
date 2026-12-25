

```python
#!/usr/bin/env python3
"""
Multi-week ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - latest_date).days.
3. If lag_days > 28 (stale): use parent logic (anchor or latest_val).
4. If lag_days <= 28 (fresh):
   a. Find anchor: closest row to target_end_date - 364 days within 28 days.
   b. Compute multi-week ratio: for each of the last min(4, n) weeks, find its
      closest prior-year counterpart (date - 364 days) within 28 days.
      Collect pairs (current_val, prior_val) where prior_val > 0.
   c. If at least 2 valid pairs: ratio = sum(current_vals) / sum(prior_vals),
      clipped to [0.25, 4.0].
   d. If exactly 1 valid pair: use that pair's ratio (single-week fallback).
      If 0 valid pairs: prediction = latest_val.
   e. prediction = (anchor_val or latest_val) * ratio.
5. Clamp to finite nonnegative.

Rationale: The parent computes ratio from a single week (latest_val / its prior-year
counterpart). A single-week ratio is sensitive to weekly noise. Averaging over the
last 4 weeks (and their prior-year counterparts) smooths the ratio estimate, giving
a more stable intensity adjustment and reducing MAE on fresh origins.
"""

import json
import os
import math

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Find anchor: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx_anchor = diffs.idxmin()
        min_diff_days = diffs.iloc[idx_anchor].days

        if min_diff_days <= 28:
            anchor_val = float(df["admissions"].iloc[idx_anchor])
        else:
            anchor_val = None

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: multi-week ratio adjustment
            num_weeks = min(4, n)
            current_vals = []
            prior_vals = []

            for i in range(n - num_weeks, n):
                curr_date = df["date"].iloc[i]
                curr_val = float(df["admissions"].iloc[i])

                # Find closest prior-year counterpart
                prior_date_target = curr_date - pd.Timedelta(days=364)
                diffs2 = (df["date"] - prior_date_target).abs()
                idx_prior = diffs2.idxmin()
                min_diff2_days = diffs2.iloc[idx_prior].days

                if min_diff2_days <= 28:
                    prior_val = float(df["admissions"].iloc[idx_prior])
                    if prior_val > 0:
                        current_vals.append(curr_val)
                        prior_vals.append(prior_val)

            if len(current_vals) >= 2:
                # Multi-week ratio
                ratio = sum(current_vals) / sum(prior_vals)
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            elif len(current_vals) == 1:
                # Single-week ratio fallback
                ratio = current_vals[0] / prior_vals[0]
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid pairs
                prediction = latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```