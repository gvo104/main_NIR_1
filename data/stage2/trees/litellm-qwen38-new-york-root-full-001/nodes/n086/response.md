

```python
#!/usr/bin/env python3
"""
Multi-week averaged YoY ratio for short-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4):
  1. For each of the last min(3, n) observations, compute the corresponding
     last-year date (obs_date - 364 days).
  2. Find the history row closest to that last-year date; if within 14 days,
     record the ratio obs_admissions / lastyear_admissions (exclude if
     lastyear_admissions == 0).
  3. Compute the mean of all valid ratios.
  4. prediction = S_target * mean_ratio.

  Fallbacks: if fewer than 1 valid ratio, fall back to S_target.
  If S_target not within 21 days, use median of all admissions.

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target)
  without any ratio computation.
  prediction = S_target
  where S_target = admissions of row closest to (target_end_date - 364 days).

  Fallback: if no row is within 21 days of target_end_date - 364, use the
  median of all admissions in the history.

- Prediction clamped to >= 0.

Applicability: Averaging the YoY ratio over the last 2-3 weeks reduces noise
from individual weekly fluctuations compared to using only the most recent
single-week ratio. This is expected to reduce MAE on the dominant subset of
short-lag origins (28 of 35 validation origins).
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
        min_diff_target = diffs_target.iloc[idx_target]

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            if min_diff_target <= pd.Timedelta(days=21):
                prediction = S_target
            else:
                # Fallback: median of all admissions
                prediction = float(df["admissions"].median())
        else:
            # Short-lag: multi-week averaged YoY ratio
            if min_diff_target > pd.Timedelta(days=21):
                # Fallback: S_target not reliable, use median
                prediction = float(df["admissions"].median())
            else:
                # Compute ratios for last min(3, n) observations
                n_recent = min(3, n)
                recent = df.iloc[-n_recent:]
                ratios = []
                for _, row in recent.iterrows():
                    obs_date = row["date"]
                    obs_adm = float(row["admissions"])
                    last_year_date = obs_date - pd.Timedelta(days=364)
                    diffs_ly = (df["date"] - last_year_date).abs()
                    idx_ly = diffs_ly.idxmin()
                    min_diff_ly = diffs_ly.iloc[idx_ly]
                    if min_diff_ly <= pd.Timedelta(days=14):
                        lastyear_adm = float(df["admissions"].iloc[idx_ly])
                        if lastyear_adm > 0:
                            ratios.append(obs_adm / lastyear_adm)

                if len(ratios) >= 1:
                    mean_ratio = float(np.mean(ratios))
                    prediction = S_target * mean_ratio
                else:
                    # Fallback: no valid ratios, use pure seasonal naive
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