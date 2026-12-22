

```python
#!/usr/bin/env python3
"""
Smoothed 2-week YoY ratio for short-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Use a smoothed 2-week YoY ratio.
  - S_target = admissions of row closest to (target_end_date - 364 days)
  - Numerator = mean of the last 2 admissions (or last 1 if n < 2)
  - Denominator = mean of admissions from the two rows closest to
    (last_date - 364d) and (second_last_date - 364d)
  - prediction = S_target * (numerator / denominator)
  - Fallback: if either mean is 0 or undefined, use pure seasonal naive (S_target).

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target).

Rationale: Single-week YoY ratios are noisy near season onset when weekly
counts are low and volatile. Averaging over 2 weeks in both numerator and
denominator stabilizes the ratio estimate, reducing variance and MAE on
short-lag origins where the ratio is most influential.

Deviation from parent: The parent used only the last observation for the
numerator and a single denominator row. This version uses 2-week means in
both numerator and denominator for improved robustness. For long-lag origins,
the parent used a damped (sqrt) ratio; this direction specifies pure seasonal
naive instead, as the 2-week smoothing is the key innovation for short-lag.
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
            # Short-lag: smoothed 2-week YoY ratio
            # Numerator: mean of last 2 admissions (or last 1 if n < 2)
            if n >= 2:
                numerator = float(df["admissions"].iloc[-2:].mean())
            else:
                numerator = float(df["admissions"].iloc[-1])

            # Denominator: mean of rows closest to (last_date - 364d) and (second_last_date - 364d)
            last_date_ly = last_date - pd.Timedelta(days=364)
            diffs_1 = (df["date"] - last_date_ly).abs()
            idx_1 = diffs_1.idxmin()
            val_1 = float(df["admissions"].iloc[idx_1])

            if n >= 2:
                second_last_date = df["date"].iloc[-2]
                second_last_date_ly = second_last_date - pd.Timedelta(days=364)
                diffs_2 = (df["date"] - second_last_date_ly).abs()
                idx_2 = diffs_2.idxmin()
                val_2 = float(df["admissions"].iloc[idx_2])
                denominator = (val_1 + val_2) / 2.0
            else:
                denominator = val_1

            if numerator > 0 and denominator > 0:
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