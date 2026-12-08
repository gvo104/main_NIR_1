```python
"""
Seasonal Naive (52-week lag) forecaster for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute target_52w = target_end_date - 364 days (52 weeks).
  3. Find the row in history whose date is closest to target_52w using
     pandas DatetimeIndex.get_indexer with method='nearest'.
  4. If the closest date is within 14 days of target_52w, use its admissions
     value as the prediction.
  5. Otherwise (no observation within 14 days, including sparse-history cases
     where the closest point is >21 days away), fall back to persistence:
     the last observation's value.
  6. Clamp prediction to max(0, value).
  7. Write to ./working/prediction.json.

Rationale: The parent's ratio-to-centered-MA seasonal index estimation uses
a 52-week MA on ~83 rows, yielding only ~31 valid ratio points spread across
52 ISO weeks. Most weeks have 0-1 ratios, so the "averaged" indices are
essentially single noisy observations. The persistence baseline (6333 MAE)
already beats the parent (7181 MAE), confirming that the added seasonal
complexity is net-negative. A direct 52-week lag lookup uses the actual
observed value from the same calendar position last year with no intermediate
estimation step, eliminating that noise.
"""

import json
import os
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    # Compute target 52 weeks ago (364 days = exactly 52 weeks)
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find closest observation to target_52w
    prediction = None
    if n > 0:
        idx = dates.get_indexer([target_52w], method="nearest")[0]
        if idx is not None and 0 <= idx < n:
            ref_date = dates[idx]
            ref_val = values[idx]
            diff_days = abs((ref_date - target_52w).days)
            if diff_days <= 14:
                prediction = ref_val

    # Fallback: persistence (last observation value)
    if prediction is None:
        prediction = values[-1]

    # Clamp to non-negative finite value
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```