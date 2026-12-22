

```python
#!/usr/bin/env python3
"""
Single-week YoY ratio for short-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Use a single-week YoY ratio.
  - S_target = admissions of row closest to (target_end_date - 364 days)
  - numerator = last admission value (single observation)
  - denominator = admissions of row closest to (last_date - 364 days)
  - prediction = S_target * (numerator / denominator)
  - Fallback: if denominator <= 0, use pure seasonal naive (S_target).

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target).

Rationale: The parent's 2-week smoothing introduces a lag bias during rapid
seasonal acceleration. Using the single last observation as the ratio numerator
better captures current momentum, reducing MAE on the short-lag origins where
the ratio is most influential.

Deviation from parent: The parent used 2-week means in both numerator and
denominator. This direction specifies the single last observation for the
numerator and a single closest row for the denominator, which is simpler and
more responsive to recent level changes.
"""

import json
import os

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
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            prediction = S_target
        else:
            # Short-lag: single-week YoY ratio
            numerator = float(df["admissions"].iloc[-1])

            # Denominator: admissions of row closest to (last_date - 364d)
            last_date_ly = last_date - pd.Timedelta(days=364)
            diffs_denom = (df["date"] - last_date_ly).abs()
            idx_denom = diffs_denom.idxmin()
            denominator = float(df["admissions"].iloc[idx_denom])

            if denominator > 0 and numerator >= 0:
                prediction = S_target * (numerator / denominator)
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