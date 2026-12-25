

```python
"""
Multi-year seasonal median for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21: forecast = last admissions value (persistence branch).
   This handles origins where the most recent observation is close to the target,
   making the last value the strongest signal.
4. Else (long-lag origins): for k = 1, 2, 3: compute candidate_date =
   target_end_date - 364*k days; find all history rows within +/-3 days of
   candidate_date; collect their admissions values.
5. If at least one value collected: forecast = median of collected values.
6. If no values found: forecast = median of all admissions in history.
7. Clip to max(0, forecast).
8. Write prediction.json. Fallback: empty history gives 0.

Rationale: For long-lag origins (e.g., 203 days), the parent's ratio scaling
uses recent peak-season values (March-April) to adjust a November target,
injecting noise. The multi-year seasonal median directly uses observations at
the target's calendar position from prior years, which is a more robust signal
and avoids cross-season ratio distortion.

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
        # Seasonal branch: multi-year median at target's calendar position
        collected = []
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                collected.extend(history.loc[mask, "admissions"].tolist())

        if len(collected) >= 1:
            forecast = float(np.median(collected))
        else:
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