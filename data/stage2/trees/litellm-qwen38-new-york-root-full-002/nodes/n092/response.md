

```python
"""
Two-week average for short-lag branch, recency-weighted seasonal average for long-lag branch.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21 (short-lag branch):
   - If history has >= 2 rows: forecast = mean of the last two observed admissions values.
   - If history has exactly 1 row: forecast = that single value (persistence fallback).
4. If gap_days > 21 (long-lag branch):
   a. For k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days.
      Find all history rows within +/-3 days of candidate_date.
      Collect (value, weight) pairs where weight = 1.0 / (1 + 0.3*(k-1)).
   b. If at least one value collected: forecast = weighted average.
   c. If no values found: forecast = median of all admissions in history.
5. Clip to max(0, forecast).
6. Write prediction.json. Fallback: empty history gives 0.

Rationale: In the short-lag branch, the last single week may be an outlier
relative to the true next-week level. Averaging the last two weeks reduces
sensitivity to single-week reporting noise while retaining responsiveness
to seasonal onset. The long-lag branch is unchanged from the parent.

Control check:
  target_end_date = 2024-11-23, last_date = 2024-11-09, gap_days = 14 <= 21.
  Last two values: 15, 55. Forecast = (15 + 55) / 2 = 35.0. Matches expected.

Deterministic, no learned parameters, < 1 second runtime.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch: mean of last two observed values
        if len(history) >= 2:
            forecast = float(history["admissions"].iloc[-2:].mean())
        else:
            # Fallback: only one row, use persistence
            forecast = float(history["admissions"].iloc[-1])
    else:
        # Long-lag branch: recency-weighted seasonal average
        collected = []  # list of (value, weight) tuples
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                weight = 1.0 / (1.0 + 0.3 * (k - 1))
                for val in history.loc[mask, "admissions"].tolist():
                    collected.append((float(val), weight))

        if len(collected) >= 1:
            total_weight = sum(w for _, w in collected)
            if total_weight > 0:
                forecast = sum(v * w for v, w in collected) / total_weight
            else:
                forecast = float(np.mean([v for v, _ in collected]))
        else:
            # No seasonal matches found; fall back to overall median
            forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```