

```python
"""
Multi-year seasonal ratio for weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   - Iterate y=1,2,3. For each y, compute A_y = value closest to
     (target_end_date - 364*y) within ±7 days, and B_y = value closest to
     (last_obs_date - 364*y) within ±7 days.
   - If A_y is not None and B_y > 0, record ratio_y = A_y / B_y.
   - If at least one valid ratio exists: prediction = last_obs_value * mean(valid_ratios).
   - Fallback: persistence (last_obs_value).
4. If gap > 28 (long-gap branch):
   - Iterate y=1,2,3. For each y, compute A_y = value closest to
     (target_end_date - 364*y) within ±7 days.
   - Average valid A_y values to get A_avg.
   - Weight w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0).
   - If A_avg found: prediction = w * A_avg + (1 - w) * last_obs_value.
   - Fallback: persistence.
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Rationale: Averaging seasonal ratios across multiple year-offsets reduces the
impact of a single anomalous flu season. When 2+ years of history are available,
one year's unusually mild or severe peak no longer dominates the ratio estimate.

Control check (short_lag case):
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09, last_obs_value = 347
- gap = 14 (short-gap branch)
- y=1: A_1 = value closest to 2023-11-24 -> 2023-11-25 (701),
       B_1 = value closest to 2023-11-09 -> 2023-11-11 (462), ratio_1 = 701/462
- y=2: A_2 = value closest to 2022-11-24 (in history),
       B_2 = value closest to 2022-11-10 (in history), ratio_2 = A_2/B_2
- y=3: A_3 = value closest to 2021-11-24 (NOT in history) -> None, skip
- prediction = 347 * mean(ratio_1, ratio_2), which differs from parent's
  347 * ratio_1 alone.
"""

import json
import math
import os
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days."""
    if len(df) == 0:
        return None
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].loc[min_diff_idx])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    max_years = 3

    if gap <= 28:
        # Short-gap branch: multi-year seasonal ratio
        ratios = []
        for y in range(1, max_years + 1):
            target_analogue_date = target_end_date - pd.Timedelta(days=364 * y)
            lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364 * y)

            A_y = find_closest_value(df, target_analogue_date)
            B_y = find_closest_value(df, lastobs_analogue_date)

            if A_y is not None and B_y is not None and B_y > 0:
                ratios.append(A_y / B_y)

        if ratios:
            prediction = last_obs_value * (sum(ratios) / len(ratios))
        else:
            # Fallback: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: multi-year analogue average with gap-adaptive weight
        A_values = []
        for y in range(1, max_years + 1):
            analogue_date = target_end_date - pd.Timedelta(days=364 * y)
            A_y = find_closest_value(df, analogue_date)
            if A_y is not None:
                A_values.append(A_y)

        if A_values:
            A_avg = sum(A_values) / len(A_values)
            w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0)
            prediction = w * A_avg + (1 - w) * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```