

```python
"""
Seasonal 3-week window average for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the observation in history whose date is closest to anchor - 7 days.
      c. Find the observation in history whose date is closest to anchor.
      d. Find the observation in history whose date is closest to anchor + 7 days.
      e. Collect their admissions values (3 values; if the same observation is
         closest to multiple target dates it is counted multiple times, giving
         implicit weighting to the center).
      f. prediction = mean of the collected values.
      g. Fallback if no observations found (should not occur with 83+ rows):
         prediction = last_val.
  - Clamp to max(0, prediction).

Rationale:
  The parent (n005, geometric mean blend, MAE 356.90) blended the seasonal anchor
  with the last observed value. Its parent (n001, pure seasonal naive, MAE 349.74)
  showed the seasonal anchor alone is superior to blending with the last value in
  long-lag cases. This direction refines the seasonal anchor by averaging a 3-week
  window centered on it, reducing single-week noise in the seasonal reference.
  This is particularly effective for long-lag forecasts where the seasonal reference
  is the dominant signal and the last observed value is from an unrelated seasonal phase.

Control check (sample n012):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - anchor = 2024-11-16 - 364 = 2023-11-18
  - Target dates: 2023-11-11, 2023-11-18, 2023-11-25
  - 2023-11-18 has value 123 (from calendar_rows)
  - All three dates fall within the history range (2022-10-01 to 2024-04-27)
  - prediction = mean of the 3 values at those dates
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

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Persistence: last observed value is the best single estimate
        prediction = last_val
    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

        # Three target dates: one week before, at anchor, one week after
        target_dates = [
            anchor - pd.Timedelta(days=7),
            anchor,
            anchor + pd.Timedelta(days=7),
        ]

        values = []
        for td in target_dates:
            diffs = (df["date"] - td).abs()
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

        if len(values) > 0:
            prediction = sum(values) / len(values)
        else:
            # Fallback: should not occur with 83+ rows and max 7-day gaps
            prediction = last_val

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```