

```python
#!/usr/bin/env python3
"""
Windowed seasonal naive for long-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Retain the parent's full YoY ratio
  logic. Scale last year's target-week value by the ratio of this year's latest
  observation to last year's same-week value.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions of row closest to (target_end_date - 364 days)
        S_recent  = admissions of row closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use windowed seasonal naive.
  (1) Compute target_last_year = target_end_date - 364 days.
  (2) Find all history rows with dates within ±7 days of target_last_year.
  (3) If at least one such row exists, prediction = mean of their admissions.
  (4) If none within ±7 days but at least one within ±21 days, use the single
      closest (parent behavior).
  (5) If no row within 21 days, use median of all admissions.

  Rationale: Averaging within a ±7-day window around the target's year-ago date
  provides a more robust seasonal baseline, reducing sensitivity to single-week
  anomalies in the long-lag origins. A single point can be an outlier relative
  to the local seasonal level; the window captures the local trend.

Fallbacks:
- Empty history: prediction = 0.
- Long-lag: if no row within ±7 days but at least one within ±21 days, use
  single closest. If no row within 21 days, use median of all admissions.
- Short-lag: if S_recent == 0 or missing, fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.
"""

import json
import os

import numpy as np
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
        last_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])
        min_diff_target = diffs_target.iloc[idx_target]

        if weeks_ahead > 4:
            # Long-lag: windowed seasonal naive
            # Step 1: Find all rows within ±7 days of target_last_year
            window_7 = pd.Timedelta(days=7)
            mask_7 = diffs_target <= window_7
            if mask_7.any():
                prediction = float(df.loc[mask_7, "admissions"].mean())
            else:
                # Step 2: If none within ±7 days, check ±21 days
                window_21 = pd.Timedelta(days=21)
                mask_21 = diffs_target <= window_21
                if mask_21.any():
                    # Use single closest (parent behavior)
                    prediction = S_target
                else:
                    # Step 3: Fallback: median of all admissions
                    prediction = float(df["admissions"].median())
        else:
            # Short-lag: full YoY ratio
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            if S_recent > 0:
                prediction = S_target * (last_admissions / S_recent)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```