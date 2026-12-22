

```python
#!/usr/bin/env python3
"""
Seasonal ratio (year-over-year intensity scaling) for weekly NY flu admissions.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by the ratio of this year's latest observation to last year's same-week value.
  This captures both seasonal timing and interannual intensity change.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions closest to (target_end_date - 364 days)
        S_recent  = admissions closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive — the
  observation closest to target_end_date - 364 days.

Fallbacks:
- Empty history: prediction = 0.
- S_recent == 0 or missing: fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Applicability: Most useful when the current flu season is ramping and its
intensity differs from last year. The ratio approach avoids the overshoot of
linear trend extrapolation and the under/over-shoot of pure seasonal naive
when interannual intensity changes significantly.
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

        if weeks_ahead > 4:
            # Long-lag: seasonal naive — closest observation to same week last year
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])
        else:
            # Short-lag: seasonal ratio
            # a) S_target: admissions of row closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_target = (df["date"] - target_last_year).abs()
            idx_target = diffs_target.idxmin()
            S_target = float(df["admissions"].iloc[idx_target])

            # b) S_recent: admissions of row closest to last_date - 364 days
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            # c) Apply ratio scaling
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