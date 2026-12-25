

```python
#!/usr/bin/env python3
"""
Single-week YoY ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json (target_end_date) and history.csv (date, admissions). Sort by date.
2. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
3. Find anchor: row closest to target_end_date - 364 days; accept if within 28 days.
4. If lag_days > 28 (stale): prediction = anchor_val if available, else latest_val.
5. If lag_days <= 28 (fresh):
   a. Find prior-year counterpart of latest observation (row closest to latest_date - 364 days,
      accept if within 28 days).
   b. If found and prior_val > 0: ratio = latest_val / prior_val, clipped to [0.25, 4.0].
      Else: ratio = 1.0.
   c. base = anchor_val if available else latest_val.
   d. prediction = base * ratio.
6. Clamp prediction to finite nonnegative.
7. Fallback: if n == 0, prediction = 0.

Rationale: The parent's 4-week equal-weight ratio dilutes the intensity signal during
seasonal ramp-up, inflating MAE on fresh origins. Reverting to the single-week ratio
(latest_val / its prior-year counterpart) restores the responsive mechanism and should
recover ~102 MAE on fresh origins, bringing total MAE back toward 334.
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
            # Fresh: single-week ratio adjustment
            # Find prior-year counterpart of latest observation
            prior_date_target = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - prior_date_target).abs()
            idx_prior = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_prior].days

            if min_diff2_days <= 28:
                prior_val = float(df["admissions"].iloc[idx_prior])
                if prior_val > 0:
                    ratio = latest_val / prior_val
                    ratio = max(0.25, min(4.0, ratio))
                else:
                    ratio = 1.0
            else:
                ratio = 1.0

            base = anchor_val if anchor_val is not None else latest_val
            prediction = base * ratio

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