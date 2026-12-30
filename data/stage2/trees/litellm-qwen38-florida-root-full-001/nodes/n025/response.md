

```python
"""
Persistence with minimal seasonal nudge (long-lag only).

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence — prediction equals the
  last observed admission value. This preserves the most recent signal without
  introducing smoothing bias.
- Long-lag (target_lag_days > 14): A very light seasonal blend of
  0.92 * last_observation + 0.08 * annual_analogue, where the annual analogue
  is the observation closest in date to (target_end_date - 364 days). The
  0.08 weight provides a small correction toward the seasonal norm without
  the large bias seen in heavier blends. Falls back to pure persistence if
  fewer than 53 rows are available.

Rationale: The parent (0.6/0.4 blend) achieved MAE 512.27. A full annual
analogue (n004) increased MAE to 416.54, implying the analogue carries some
signal but is too strong at higher weights. Reducing the weight to 0.08 keeps
the prediction close to persistence while allowing a small seasonal adjustment.

Control check:
  target_end_date = 2024-11-16, last_obs = 266 (2024-04-27),
  analogue_date = 2023-11-17, closest row = 2023-11-18 (admissions=652),
  prediction = 0.92*266 + 0.08*652 = 244.72 + 52.16 = 296.88.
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
        # Long-lag: very light seasonal blend
        recent = float(df["admissions"].iloc[-1])
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.92 * recent + 0.08 * analogue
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