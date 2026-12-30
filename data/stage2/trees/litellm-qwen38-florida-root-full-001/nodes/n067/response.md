

```python
"""
Short-lag prior-year growth guard for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap > 60 (long lag):
  - Blend 50/50: prediction = 0.5 * last_value + 0.5 * analogue_value
  - Analogue is the observation closest to (target_end_date - 364 days) within 14 days
  - If no observation within 14 days, use median of all observations
- If gap <= 60 (short lag):
  - Start with prediction = last_value (pure persistence)
  - If gap <= 21 (very short lag):
    - Find a_t: observation nearest to (target_end_date - 364 days) within 14 days
    - Find a_l: observation nearest to (last_date - 364 days) within 14 days
    - Ties broken by earlier date
    - If both exist, a_l > 0, last_value < a_l, and a_t > 1.1 * a_l:
      - growth = min(max(a_t / a_l, 1.0), 1.25)
      - prediction = last_value * growth
    - Otherwise keep last_value
- Clamp to >= 0 and finite.

Rationale: For short 14-day gaps, pure persistence ignores prior-year seasonal
acceleration. If the latest value is below the prior-year same-offset week and
the prior-year target-week value grew >10%, scaling the latest value by the
capped prior-year growth should reduce underestimation in growing weeks while
leaving already-high values unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_within(df, target_date, max_days=14):
    """Find the row in df whose date is closest to target_date within max_days.
    Ties broken by earlier date. Returns (date, value) or None."""
    if len(df) == 0:
        return None

    diffs = (df["date"] - target_date).abs()
    # Filter to within max_days
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None

    filtered_diffs = diffs[mask]
    min_diff = filtered_diffs.min()

    # Find all rows with the minimum difference
    candidates = df[mask & (diffs == min_diff)]

    # Ties broken by earlier date
    candidates = candidates.sort_values("date")
    best = candidates.iloc[0]

    return (best["date"], float(best["admissions"]))


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Fallback: if history is empty, output 0
    if len(df) < 1:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap > 60:
        # Long lag: blend last value with annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        result = find_nearest_within(df, analogue_target, max_days=14)
        if result is not None:
            analogue_value = result[1]
        else:
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.5 * last_value + 0.5 * analogue_value
    else:
        # Short lag: start with pure persistence
        prediction = last_value

        # Very short lag: check prior-year growth guard
        if gap <= 21:
            # Find a_t: nearest to target_end_date - 364 days within 14 days
            a_t_target = target_end_date - pd.Timedelta(days=364)
            a_t_result = find_nearest_within(df, a_t_target, max_days=14)

            # Find a_l: nearest to last_date - 364 days within 14 days
            a_l_target = last_date - pd.Timedelta(days=364)
            a_l_result = find_nearest_within(df, a_l_target, max_days=14)

            if a_t_result is not None and a_l_result is not None:
                a_t = a_t_result[1]
                a_l = a_l_result[1]

                if a_l > 0 and last_value < a_l and a_t > 1.1 * a_l:
                    growth = min(max(a_t / a_l, 1.0), 1.25)
                    prediction = last_value * growth

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```