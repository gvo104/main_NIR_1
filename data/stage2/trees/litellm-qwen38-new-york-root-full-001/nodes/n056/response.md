

```python
"""
Seasonal-ratio blend for short-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days
    (short-lag branch):
      a. Damped trend: if len>=2, trend = last + 0.5*(last - prev); else trend = last.
      b. Seasonal ratio: find ly_last = observation closest to (last_date - 364 days);
         find ly_target = observation closest to (target_end_date - 364 days).
      c. If ly_last > 0: seasonal = (last / ly_last) * ly_target.
      d. Fallback: if ly_last <= 0, seasonal = trend.
      e. prediction = 0.6 * trend + 0.4 * seasonal.
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find observations closest to anchor - 7, anchor, anchor + 7.
      c. prediction = mean of the 3 values.
      d. Fallback: prediction = last_val.
  - Clamp prediction to max(0, prediction).

Rationale:
  The damped trend captures recent momentum but discards the seasonal trajectory.
  Blending with a seasonal ratio (current_level / last_year_same_time * last_year_target_time)
  adds a second signal reflecting the expected seasonal shape over the 2-week horizon.
  This should reduce error when the 2-point trend is noisy or when the seasonal pattern
  is strong (rising or falling phase).

Control check (sample n056):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - last_val = 55, prev_val = 15
  - trend = 55 + 0.5*(55 - 15) = 75.0
  - ly_last: closest to 2024-11-09 - 364d = 2023-11-10 -> 2023-11-11, value = 88
  - ly_target: closest to 2024-11-23 - 364d = 2023-11-23 -> 2023-11-25, value = 178
  - seasonal = (55/88) * 178 = 111.25
  - prediction = 0.6*75 + 0.4*111.25 = 45 + 44.5 = 89.5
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
        # Short-lag branch: damped trend + seasonal ratio blend

        # Damped trend
        if len(df) >= 2:
            prev_val = float(df["admissions"].iloc[-2])
            trend = last_val + 0.5 * (last_val - prev_val)
        else:
            trend = last_val

        # Seasonal ratio components
        ly_last_target = last_date - pd.Timedelta(days=364)
        ly_target_target = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to (last_date - 364 days)
        diffs_last = (df["date"] - ly_last_target).abs()
        idx_last = diffs_last.idxmin()
        ly_last = float(df["admissions"].iloc[idx_last])

        # Find observation closest to (target_end_date - 364 days)
        diffs_target = (df["date"] - ly_target_target).abs()
        idx_target = diffs_target.idxmin()
        ly_target = float(df["admissions"].iloc[idx_target])

        # Seasonal ratio with fallback for zero denominator
        if ly_last > 0:
            seasonal = (last_val / ly_last) * ly_target
        else:
            seasonal = trend

        # Blend
        prediction = 0.6 * trend + 0.4 * seasonal

    else:
        # Long-lag branch: 3-week window average around seasonal anchor
        anchor = target_end_date - pd.Timedelta(days=364)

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