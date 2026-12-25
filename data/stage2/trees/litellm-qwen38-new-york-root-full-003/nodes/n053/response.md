

```python
"""
Long-lag amplitude-trend calibrated annual analogue for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: mean of last up to 3 rows (short-lag branch, same as parent).
- If lag_days > 28:
  1. base = admissions of the row closest to (target_end_date - 364 days)
  2. recent = admissions at the most recent observation date d
  3. prior = admissions of the row closest to (d - 364 days)
  4. ratio = recent / prior (clipped to [0.5, 1.5], default 1.0 if prior <= 0 or nonfinite)
  5. forecast = base * ratio
  6. Fallback: if base is missing/nonfinite, use median of rows within 14 days of ref_date, else 0.

This improves on the parent by scaling the annual analogue with a capped year-over-year
amplitude trend from the most recently completed season. The parent used the unadjusted
annual analogue (123 in the check case), while this approach captures that the 2024-04
season was much more intense than 2023-04 (163 vs 37), yielding a forecast of 184.5.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    if df.empty:
        forecast = 0.0
    else:
        df = df.sort_values("date").reset_index(drop=True)
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            n = min(3, len(df))
            forecast = float(df["admissions"].tail(n).mean())
        else:
            # Annual analogue base: closest row to target_end_date - 364 days
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            idx_base = date_diffs.idxmin()
            base = float(df.loc[idx_base, "admissions"])

            # Amplitude-trend ratio: recent season intensity vs prior year same week
            d = last_date
            recent = float(df.iloc[-1]["admissions"])
            prior_date = d - pd.Timedelta(days=364)
            prior_diffs = (df["date"] - prior_date).abs()
            idx_prior = prior_diffs.idxmin()
            prior = float(df.loc[idx_prior, "admissions"])

            if prior > 0 and np.isfinite(recent):
                ratio = recent / prior
            else:
                ratio = 1.0

            ratio = max(0.5, min(1.5, ratio))

            if np.isfinite(base) and base >= 0:
                forecast = base * ratio
            else:
                # Fallback: median of rows within 14 days of ref_date
                mask = (df["date"] - ref_date).abs() <= pd.Timedelta(days=14)
                if mask.any():
                    forecast = float(df.loc[mask, "admissions"].median())
                else:
                    forecast = 0.0

    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```