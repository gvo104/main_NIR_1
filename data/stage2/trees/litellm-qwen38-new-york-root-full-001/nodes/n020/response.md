

```python
#!/usr/bin/env python3
"""
Damped YoY ratio for long-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by the full ratio of this year's latest observation to last year's same-week value.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions of row closest to (target_end_date - 364 days)
        S_recent  = admissions of row closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use a damped (square-root) YoY ratio
  to partially capture interannual intensity change without over-extrapolating
  the phase difference between the recent peak and the target week.
  prediction = S_target * (last_admissions / S_recent)**0.5
  where S_target and S_recent are defined as above.

  Rationale: When the current season is much more intense than last year
  (e.g., peak 411 vs ~37 at same phase), pure seasonal naive under-predicts.
  The full ratio would over-correct because the recent observation is near
  peak while the target is in the declining/low phase. The square root dampens
  the correction, capturing part of the intensity shift.

Fallbacks:
- Empty history: prediction = 0.
- S_recent == 0 or missing: fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Applicability: Most useful when the current flu season intensity differs
significantly from last year and the forecast origin is far from the target
(long lag means we're forecasting well past the last available observation).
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

        # S_recent: admissions of row closest to last_date - 364 days
        recent_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - recent_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        S_recent = float(df["admissions"].iloc[idx_recent])

        if weeks_ahead > 4:
            # Long-lag: damped YoY ratio (square root)
            if S_recent > 0:
                ratio = last_admissions / S_recent
                prediction = S_target * (ratio ** 0.5)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target
        else:
            # Short-lag: full YoY ratio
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