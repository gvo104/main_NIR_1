

```python
"""
Short-lag seasonal floor for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21 (short-lag branch):
   a. Find the seasonal analogue A: the history row whose date is closest to
      (target_end_date - 364 days). Use ±3 day tolerance. If no row found
      within ±3 days, widen to ±7 days. If still none, A = None.
   b. If A is not None and last_value < 0.5 * A:
      forecast = max(last_value, 0.4 * A)
   c. Else: forecast = last_value (persistence)
4. If gap_days > 21 (long-lag branch): multi-year seasonal median (same as parent).
5. Clip to max(0, forecast). Write prediction.json.

Rationale: When the last observed value is well below the seasonal analogue
(last year's same calendar position), the flu season is still ramping up and
pure persistence underestimates the target week. Applying a floor of 0.4× the
seasonal analogue when last_value < 0.5×analogue captures the expected seasonal
growth without overcommitting when the season is already at or above last
year's level. This is expected to reduce MAE on short-lag origins that fall in
the early-to-mid growth phase of the season.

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
    last_value = float(history["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch with seasonal floor
        # Find seasonal analogue: closest row to (target_end_date - 364 days)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        diffs = (history["date"] - analogue_target).abs()

        # Try ±3 days first
        mask_3 = diffs <= pd.Timedelta(days=3)

        if mask_3.any():
            # Find the closest one within ±3 days
            idx = diffs[mask_3].idxmin()
            A = float(history.loc[idx, "admissions"])
        else:
            # Widen to ±7 days
            mask_7 = diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                idx = diffs[mask_7].idxmin()
                A = float(history.loc[idx, "admissions"])
            else:
                A = None

        if A is not None and last_value < 0.5 * A:
            forecast = max(last_value, 0.4 * A)
        else:
            forecast = last_value
    else:
        # Long-lag branch: multi-year seasonal median (same as parent)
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