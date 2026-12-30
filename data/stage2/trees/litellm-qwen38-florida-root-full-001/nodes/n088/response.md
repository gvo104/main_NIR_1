

```python
"""
Pure seasonal analogue for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read ./input/history.csv (parse dates, sort) and ./input/task.json.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: prediction = last_val (persistence).
  4. If lag_days > 28 (long-lag branch):
     (a) seasonal_date = target_end_date - 364 days.
     (b) Find all rows with |date - seasonal_date| <= 21 days.
         If any exist, prediction = median of their admissions.
     (c) Fallback: expand window to ±35 days. If still none, prediction = last_val.
  5. Clamp: if prediction is not finite or < 0, set to 0.0.
  6. Write {"prediction": prediction} to ./working/prediction.json.

Rationale (deviation from parent):
  The parent multiplied the seasonal median by a cross-season YoY intensity ratio
  (spring-to-spring), which systematically over-predicted on long-lag origins where
  the last available observations are from spring and the target is in fall/winter.
  Spring-to-November intensity ratios are unstable year-to-year, causing the ratio
  to inflate predictions (e.g., 288/137≈2.1 capped at 2.0, inflating ~652 to ~1304).
  Removing the ratio and using the seasonal median alone is expected to reduce MAE.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = 203 > 28 → long-lag branch
  - seasonal_date = 2024-11-16 - 364 days = 2023-11-18
  - Row 2023-11-18 (admissions=652) is within ±21 days
  - prediction = median([652]) = 652.0
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: pure seasonal analogue (no ratio)
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        if mask_21.any():
            prediction = float(df.loc[mask_21, "admissions"].median())
        else:
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            if mask_35.any():
                prediction = float(df.loc[mask_35, "admissions"].median())
            else:
                prediction = last_val

    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```