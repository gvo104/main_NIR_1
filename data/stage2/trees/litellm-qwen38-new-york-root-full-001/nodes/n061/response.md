

```python
"""
Seasonal-ratio adjusted persistence for short-lag, same-week-last-year anchor for long-lag.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      (1) last_date, last_val = last row.
      (2) last_ly_date = last_date - 364 days; find closest row -> last_ly_val.
      (3) target_ly_date = target_end_date - 364 days; find closest row -> target_ly_val.
      (4) If last_ly_val > 0: ratio = target_ly_val / last_ly_val; prediction = last_val * ratio.
      (5) Fallback if last_ly_val == 0 or not found: prediction = last_val (pure persistence).
  - If gap_days > 28 days (long-lag branch):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. prediction = seasonal_val.
      d. Fallback: if no seasonal row can be found but a last row exists, use the last admissions.
  - Fallback for empty history: prediction = 0.0.
  - Clamp to nonnegative and write prediction.json.

Rationale:
  In the short-lag case, the year-over-year seasonal ratio captures the expected
  growth or decline between the last observed week and the target week. When the
  flu season is in a rapid growth or decay phase, this ratio-adjusted prediction
  better reflects the expected trajectory than raw persistence or a simple mean.
  When the ratio is near 1, the prediction stays close to persistence.

Control check (sample n029-d001):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - last_ly_date = 2024-11-09 - 364 = 2023-11-10, closest row: 2023-11-11 (admissions=88)
  - target_ly_date = 2024-11-23 - 364 = 2023-11-24, closest row: 2023-11-25 (admissions=178)
  - ratio = 178/88 ~ 2.0227
  - prediction = 55 * 2.0227 ~ 111.25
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

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: seasonal-ratio adjusted persistence
            last_ly_date = last_date - pd.Timedelta(days=364)
            target_ly_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to last_ly_date
            diffs_last_ly = (df["date"] - last_ly_date).abs()
            idx_last_ly = diffs_last_ly.idxmin()
            last_ly_val = float(df["admissions"].iloc[idx_last_ly])

            # Find closest row to target_ly_date
            diffs_target_ly = (df["date"] - target_ly_date).abs()
            idx_target_ly = diffs_target_ly.idxmin()
            target_ly_val = float(df["admissions"].iloc[idx_target_ly])

            if last_ly_val > 0:
                ratio = target_ly_val / last_ly_val
                prediction = last_val * ratio
            else:
                # Fallback: pure persistence when last year's same-week value is zero
                prediction = last_val
        else:
            # Long-lag branch: same-week-last-year anchor
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```