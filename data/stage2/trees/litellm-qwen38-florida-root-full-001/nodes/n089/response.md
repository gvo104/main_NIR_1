

```python
"""
Same-season trend ratio for long-lag seasonal forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read ./input/history.csv (parse dates, sort) and ./input/task.json.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: prediction = last_val (short-lag persistence).
  4. If lag_days > 28 (long-lag branch):
     (a) seasonal_date = target_end_date - 364 days.
         Find rows within ±21 days of seasonal_date; seasonal_median = their median.
         Fallback: ±35 days, else last_val.
     (b) Find the row closest to seasonal_date within ±14 days; call its value val_1yr.
     (c) Find the row closest to (seasonal_date - 364 days) within ±14 days; call its value val_2yr.
     (d) If both found and val_2yr > 0: ratio = val_1yr / val_2yr, capped to [0.5, 2.0].
         Else ratio = 1.0 (pure seasonal analogue).
     (e) prediction = seasonal_median * ratio.
  5. Clamp: if not finite or < 0, set to 0.0.
  6. Write {"prediction": prediction} to ./working/prediction.json.

Rationale:
  The parent computes the YoY ratio from the last 4 rows of history (typically spring data)
  and applies it to the November seasonal median. This cross-seasonal transfer assumes spring
  intensity scales proportionally to winter, which over-predicts when spring is relatively
  strong but winter is not. This implementation instead uses the same-season (November)
  ratio: val_1yr / val_2yr where both are November observations. This directly measures
  the year-to-year trajectory in the same season, avoiding the cross-seasonal assumption.

  Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
    - Last row: 2024-04-27, admissions=266
    - lag_days = 203 > 28 → long-lag branch
    - seasonal_date = 2023-11-18; row at 2023-11-18 has 652 → seasonal_median ≈ 652
    - val_1yr: closest to 2023-11-18 within ±14 days → 652
    - val_2yr: closest to 2022-11-19 within ±14 days → some November 2022 value
    - ratio = 652 / val_2yr (capped [0.5, 2.0])
    - prediction = 652 * ratio (closer to 652 than parent's ~1304)
"""

import json
import os
import pandas as pd
import numpy as np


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
        # Long-lag branch: seasonal median with same-season trend ratio

        # (a) Seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        if mask_21.any():
            seasonal_median = float(df.loc[mask_21, "admissions"].median())
        else:
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            if mask_35.any():
                seasonal_median = float(df.loc[mask_35, "admissions"].median())
            else:
                seasonal_median = last_val

        # (b) Find val_1yr: row closest to seasonal_date within ±14 days
        diffs_1yr = (df["date"] - seasonal_date).abs()
        idx_1yr = diffs_1yr.idxmin()
        gap_1yr = diffs_1yr.min()

        if gap_1yr <= pd.Timedelta(days=14):
            val_1yr = float(df.loc[idx_1yr, "admissions"])
        else:
            val_1yr = None

        # (c) Find val_2yr: row closest to (seasonal_date - 364 days) within ±14 days
        seasonal_date_2yr = seasonal_date - pd.Timedelta(days=364)
        diffs_2yr = (df["date"] - seasonal_date_2yr).abs()
        idx_2yr = diffs_2yr.idxmin()
        gap_2yr = diffs_2yr.min()

        if gap_2yr <= pd.Timedelta(days=14):
            val_2yr = float(df.loc[idx_2yr, "admissions"])
        else:
            val_2yr = None

        # (d) Compute same-season ratio
        if val_1yr is not None and val_2yr is not None and val_2yr > 0:
            ratio = val_1yr / val_2yr
            ratio = float(np.clip(ratio, 0.5, 2.0))
        else:
            ratio = 1.0

        # (e) Final prediction
        prediction = seasonal_median * ratio

    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```