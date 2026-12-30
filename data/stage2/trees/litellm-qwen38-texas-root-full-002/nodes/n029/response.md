

```python
#!/usr/bin/env python3
"""
Long-lag seasonal anchor with shrunk spring ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Let last_date be the maximum remaining date and target_lag_days = target_end_date - last_date.
- If target_lag_days <= 28: prediction = admissions of the last row.
- If target_lag_days > 28 (long-lag branch):
  1. A = nearest admissions row to (target_end_date - 365 days) within 7 days
     (tie: earlier date); if none, use nearest within 35 days.
  2. C = admissions at last_date.
  3. S = nearest admissions row to (last_date - 365 days) within 7 days
     (tie: earlier date).
  4. If A is missing: prediction = median of last min(12, len) rows, or median of all.
  5. If A is found:
     - factor = 1.0
     - If S is found and S > 0: r = C / S, clip r to [0.8, 1.25],
       factor = 1 + 0.25 * (r - 1)
     - prediction = A * factor
- Clip to >= 0 and write finite JSON.

Rationale: The parent (seasonal naive) uses the prior-year same-week value directly.
This direction adds a bounded current-spring/prior-spring ratio, shrunk 25% toward 1,
to incorporate additional released intensity information without the full-ratio noise
seen in n005 (MAE 704.5 vs parent 685.6). The shrinkage keeps adjustments modest.

Check trace (sample n029):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 28 → long branch.
  anchor = 2023-11-17; nearest within 7d is 2023-11-18 (A=373).
  C = 150 (at 2024-04-27).
  S anchor = 2023-04-27; nearest within 7d is 2023-04-29 (S=110).
  r = 150/110 = 1.3636 → clipped to 1.25.
  factor = 1 + 0.25*(1.25-1) = 1.0625.
  prediction = 373 * 1.0625 = 396.3125. ✓
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: use the last row's admissions
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal anchor with shrunk spring ratio
            # Step 1: Find A (prior-year target anchor)
            anchor_target = target_end_date - timedelta(days=365)
            A = find_nearest_value(df, anchor_target, max_days=7)
            if A is None:
                # Widen search to 35 days
                A = find_nearest_value(df, anchor_target, max_days=35)

            if A is None:
                # Fallback: median of last min(12, len) rows, or median of all
                n = min(12, len(df))
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-n:].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Step 2: C = admissions at last_date
                C = float(df["admissions"].iloc[-1])

                # Step 3: Find S (prior-year same-week as last_date)
                anchor_s = last_date - timedelta(days=365)
                S = find_nearest_value(df, anchor_s, max_days=7)

                # Step 4: Compute factor
                factor = 1.0
                if S is not None and S > 0:
                    r = C / S
                    r = max(0.8, min(1.25, r))
                    factor = 1.0 + 0.25 * (r - 1.0)

                # Step 5: prediction = A * factor
                prediction = A * factor

    # Clip to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```