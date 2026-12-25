

```python
"""
Widened long-lag recency-weighted seasonal average for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21: forecast = last admissions value (persistence branch).
4. If gap_days > 21 (long-lag branch):
   a. For k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days.
      Find all history rows within +/-7 days of candidate_date (widened from parent's +/-3).
      Collect (value, weight) pairs where weight = 1.0 / (1 + 0.3*(k-1)).
      This gives weights: k=1 -> 1.0, k=2 -> ~0.769, k=3 -> ~0.556.
   b. If at least one value collected: forecast = weighted average =
      sum(value_i * w_i) / sum(w_i).
   c. If no values found: forecast = median of all admissions in history.
5. Clip to max(0, forecast).
6. Write prediction.json. Fallback: empty history gives 0.

Deviation from parent: The seasonal position search window is widened from +/-3 days
to +/-7 days. This captures adjacent weekly observations at the target's calendar
position, yielding 2-3 data points per year instead of exactly 1. This reduces
variance in the seasonal estimate and should improve accuracy on long-lag origins
where a single point is noisy.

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
        # Persistence branch: use last observed value
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Long-lag branch: recency-weighted seasonal average with +/-7 day window
        collected = []  # list of (value, weight) tuples
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=7)
            if mask.any():
                weight = 1.0 / (1.0 + 0.3 * (k - 1))
                for val in history.loc[mask, "admissions"].tolist():
                    collected.append((float(val), weight))

        if len(collected) >= 1:
            total_weight = sum(w for _, w in collected)
            if total_weight > 0:
                forecast = sum(v * w for v, w in collected) / total_weight
            else:
                # Shouldn't happen if at least one value exists, but guard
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