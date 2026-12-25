

```python
"""
Single-week seasonal anchor for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the single observation in history whose date is closest to anchor.
      c. prediction = that observation's admissions value.
      d. Fallback if history is empty (should not occur with 83+ rows):
         prediction = last_val.
  - Clamp to max(0, prediction).

Rationale:
  The parent (n012, 3-week window average, MAE 350.37) regressed versus the
  single-week seasonal anchor (n001, MAE 349.74) because adjacent weeks in the
  flu season are in different phases and add noise to the anchor. Reverting to
  the single closest observation to the anchor should recover ~0.6 MAE on the
  7 long-lag origins.

Control check (sample n026):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - anchor = 2024-11-16 - 364 = 2023-11-18
  - 2023-11-18 has value 123 (from calendar_rows)
  - prediction = 123.0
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
        # Fallback for empty history (should not occur)
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Persistence: last observed value is the best single estimate
            prediction = last_val
        else:
            # Long-lag branch: single closest observation to seasonal anchor
            anchor = target_end_date - pd.Timedelta(days=364)

            diffs = (df["date"] - anchor).abs()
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