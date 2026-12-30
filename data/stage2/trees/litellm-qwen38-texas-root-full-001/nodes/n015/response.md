

```python
#!/usr/bin/env python3
"""
Multi-point seasonal ratio with smoothed recent level for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute multi-point seasonal ratios: for k in [1, 3, 5], compute
   ratio_k = value(d0) / value(d0 - 14*k days) using find_value_at_date with max_diff_days=14.
   Discard any ratio where the denominator is 0 or missing. Average the remaining valid ratios.
3. Compute smoothed recent: take the last 4 observations (or fewer if history is short),
   apply exponential weights [0.4, 0.3, 0.2, 0.1] (normalized to sum to 1, adjusted if fewer
   than 4 points). The most recent observation receives the highest weight.
4. Prediction = smoothed_recent * average_ratio.
5. Fallback: if average_ratio is unavailable (all denominators zero or missing), use the
   direct analogue value at d0. If analogue is also missing, use mean of last 3 observations.
6. Clamp to nonnegative finite.

Applicability: Best when the current season is tracking at a different intensity than the
previous year. Averaging multiple seasonal slope estimates at different offsets (1-week,
3-week, 5-week) reduces variance from single-week noise while preserving the core mechanism
of scaling current intensity by expected seasonal slope. The smoothed recent base further
reduces sensitivity to anomalous values in any single week.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Compute multi-point ratios: ratio_k = value(d0) / value(d0 - 14*k days)
        ratios = []
        for k in [1, 3, 5]:
            d_offset = pd.Timestamp(target_end_date - timedelta(days=364 + 14 * k))
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            val_d_offset = find_value_at_date(df, d_offset, max_diff_days=14)

            if val_d0 is not None and val_d_offset is not None and val_d_offset > 0:
                ratios.append(val_d0 / val_d_offset)

        # Compute smoothed recent: last 4 observations with exponential weights
        n_recent = min(4, len(df))
        recent_values = df["admissions"].tail(n_recent).values.tolist()

        if n_recent == 4:
            weights = [0.4, 0.3, 0.2, 0.1]
        elif n_recent == 3:
            weights = [0.4, 0.3, 0.2]
        elif n_recent == 2:
            weights = [0.4, 0.3]
        else:
            weights = [0.4]

        # Normalize weights to sum to 1
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        # Apply weights: most recent gets highest weight (0.4)
        # recent_values is ordered oldest to newest, so reverse it
        smoothed_recent = sum(w * v for w, v in zip(weights, reversed(recent_values)))

        # Primary mechanism: smoothed recent scaled by average seasonal ratio
        if ratios:
            average_ratio = sum(ratios) / len(ratios)
            prediction = smoothed_recent * average_ratio
        else:
            # Fallback: use direct analogue
            analogue = find_value_at_date(df, d0, max_diff_days=14)
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```