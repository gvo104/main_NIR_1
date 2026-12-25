

```python
#!/usr/bin/env python3
"""
Damped season-intensity ratio for stale origins in weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Sort by date.
2. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
3. Find anchor: row closest to target_end_date - 364 days; accept if within 28 days.
4. If lag_days <= 28 (fresh): use single-week ratio from latest obs to its prior-year
   counterpart (within 28 days). prediction = (anchor_val or latest_val) * ratio,
   ratio clipped to [0.25, 4.0].
5. If lag_days > 28 (stale): find prior-year counterpart of latest obs (within 28 days).
   Apply a damped ratio: damped_ratio = 1 + (raw_ratio - 1) * 0.5, clipped to [0.25, 4.0].
   prediction = anchor_val * damped_ratio (fallback to anchor_val or latest_val if
   prior-year counterpart unavailable or zero).
6. Clamp to finite nonnegative.

Rationale: For stale origins where the latest observation lags the target by >28 days,
the unadjusted same-week-last-year anchor implicitly assumes identical seasonal intensity.
When the current season is markedly stronger or weaker (e.g., April admissions ~4x last
year), the anchor under- or over-predicts. A damped ratio from the latest observation to
its prior-year counterpart captures the season-level shift while the 0.5 damping prevents
over-committing to a single-week ratio from a different part of the season.

Control check (long_lag):
  latest=2024-04-27 (163), prior=2023-04-29 (37), anchor=2023-11-18 (123)
  raw_ratio=163/37≈4.41, damped=1+(4.41-1)*0.5≈2.70, prediction≈123*2.70≈332
"""

import json
import os
import math

import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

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
            # Stale: damped season-intensity ratio
            prior_date_target = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - prior_date_target).abs()
            idx_prior = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_prior].days

            if min_diff2_days <= 28:
                prior_val = float(df["admissions"].iloc[idx_prior])
                if prior_val > 0 and anchor_val is not None:
                    raw_ratio = latest_val / prior_val
                    damped_ratio = 1.0 + (raw_ratio - 1.0) * 0.5
                    damped_ratio = max(0.25, min(4.0, damped_ratio))
                    prediction = anchor_val * damped_ratio
                else:
                    prediction = anchor_val if anchor_val is not None else latest_val
            else:
                # No prior-year counterpart found
                prediction = anchor_val if anchor_val is not None else latest_val
        else:
            # Fresh: single-week ratio
            prior_date_target = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - prior_date_target).abs()
            idx_prior = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_prior].days

            if min_diff2_days <= 28:
                prior_val = float(df["admissions"].iloc[idx_prior])
                if prior_val > 0:
                    ratio = latest_val / prior_val
                    ratio = max(0.25, min(4.0, ratio))
                    base = anchor_val if anchor_val is not None else latest_val
                    prediction = base * ratio
                else:
                    base = anchor_val if anchor_val is not None else latest_val
                    prediction = base
            else:
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```