

```python
"""
Conditional spike damping for short-lag with seasonal nudge for long-lag.

Mechanism:
- Short-lag (target_lag_days <= 14):
  - If n_rows >= 5: compute median of the 4 observations immediately before
    the last. If the last observation exceeds 2x that median (indicating a
    spike or rapid onset), blend 50/50 with the recent median to damp the
    over-prediction. Otherwise, use pure persistence.
  - If n_rows < 5: pure persistence (fallback).
- Long-lag (target_lag_days > 14):
  - If n_rows >= 53: 0.92 * last_observation + 0.08 * annual_analogue,
    where the annual analogue is the observation closest in date to
    (target_end_date - 364 days).
  - If n_rows < 53: pure persistence (fallback).

Rationale: The parent (pure persistence for short-lag, light seasonal blend
for long-lag) achieved MAE 406.79. On spike weeks (where the last observation
jumps well above the recent level), pure persistence over-predicts the next
week. A conditional 50/50 blend with the recent median only activates when
last > 2*median(preceding 4), leaving normal weeks unchanged. This should
reduce MAE on the subset of short-lag origins where a spike occurs.

Control check:
  target_end_date = 2024-11-23, last_obs = 347 (2024-11-09),
  target_lag_days = 14 (short-lag branch).
  Preceding 4: [17, 135, 113, 101], median = 107.
  347 > 2*107 = 214, so spike damping triggers.
  Prediction = 0.5*347 + 0.5*107 = 227.0.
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
    last_val = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: conditional spike damping
        if n_rows >= 5:
            # Median of the 4 observations immediately before the last
            preceding_4 = df["admissions"].iloc[-5:-1].values
            med = float(np.median(preceding_4))
            if last_val > 2.0 * med:
                prediction = 0.5 * last_val + 0.5 * med
            else:
                prediction = last_val
        else:
            # Fallback: pure persistence
            prediction = last_val
    else:
        # Long-lag: very light seasonal blend
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.92 * last_val + 0.08 * analogue
        else:
            # Fallback: persistence if insufficient history for analogue
            prediction = last_val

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