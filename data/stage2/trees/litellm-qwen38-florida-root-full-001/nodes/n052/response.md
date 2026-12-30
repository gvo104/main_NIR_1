

```python
"""
Persistence with increased seasonal nudge for long-lag forecasts (0.15 weight).

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence — prediction equals the
  last observed admission value. This preserves the most recent signal without
  introducing smoothing bias.
- Long-lag (target_lag_days > 14): A seasonal blend of
  0.85 * last_observation + 0.15 * annual_analogue, where the annual analogue
  is the observation closest in date to (target_end_date - 364 days). The
  0.15 weight provides a moderate correction toward the seasonal norm,
  addressing the case where the last observation is from the off-season
  (e.g., spring) but the target is in the peak season (e.g., November).
  Falls back to pure persistence if fewer than 53 rows are available.

Rationale: The parent's 0.08 weight was chosen as a 'very light' nudge after
n004 (full analogue switch for long-lag) scored 416.54. However, n004 used
the analogue at full weight (1.0), and the optimal weight is likely between
0.08 and 1.0. The long_lag case shows last_obs=266 (spring) vs
analogue=652 (November), suggesting the true value is likely closer to the
seasonal norm than to the spring value. Increasing to 0.15 gives the annual
analogue more influence while keeping the prediction anchored to the most
recent observation.

Control check:
  target_end_date = 2024-11-16, last_obs = 266 (2024-04-27),
  analogue_date = 2024-11-16 - 364 days = 2023-11-17,
  closest row = 2023-11-18 (admissions=652),
  prediction = 0.85*266 + 0.15*652 = 226.10 + 97.80 = 323.90.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: pure persistence
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: seasonal blend with 0.15 weight on analogue
        recent = float(df["admissions"].iloc[-1])
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.85 * recent + 0.15 * analogue
        else:
            # Fallback: persistence if insufficient history for analogue
            prediction = recent

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```