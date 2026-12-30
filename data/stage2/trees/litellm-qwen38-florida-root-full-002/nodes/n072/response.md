

```python
#!/usr/bin/env python3
"""
Long-lag relative-seasonal persistence for weekly Florida influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag regime):
  - Damped seasonal-ratio persistence (same as parent)
- If lag_days > 28 (long-lag regime):
  - Filter history to dates <= issue_date
  - L = last finite nonnegative admissions, last_date = its date
  - target_52 = target_end_date - 364 days, last_52 = last_date - 364 days
  - If no history date within 7 days of either target, retry that one with 365 days
  - Find A_t (value at target_52) and A_l (value at last_52)
  - If A_t finite nonnegative and A_l finite positive:
    s = A_t / A_l, clip to [0.5, 4.0], prediction = L * (1.0 + 0.25 * (s - 1.0))
  - If A_t finite nonnegative but A_l missing or zero:
    prediction = 0.5 * L + 0.5 * A_t
  - If A_t missing:
    prediction = median of last 8 finite nonnegative admissions (or L if none)
  - Clip to nonnegative, ensure finite

Applicability: For long lead times (161-203 days), the 52-week ETS can collapse to
a nearly constant multi-week forecast. This approach uses the prior-year relative
movement from the last-observed season to the target season to produce a
date-dependent forecast that varies with the target date rather than repeating
a stale long-lag prediction.

Deviation: None. The implementation follows the direction exactly.
"""

import json
import os
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def find_nearest_value(df, target_date, max_days=7):
    """Find the admissions value at the history date closest to target_date,
    accepting only dates within max_days. Returns None if no suitable date found."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        val = df["admissions"].iloc[closest_idx]
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return float(val)
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        # Filter to dates <= issue_date (safety; input should already comply)
        df = df[df["date"] <= issue_date].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag regime: damped seasonal-ratio persistence (parent)
                target_prior = target_end_date - timedelta(days=364)
                last_prior = last_date - timedelta(days=364)

                A_t = find_nearest_value(df, target_prior, max_days=7)
                A_l = find_nearest_value(df, last_prior, max_days=7)

                if A_l is None or A_l <= 0:
                    prediction = last_value
                elif A_t is None:
                    prediction = last_value
                else:
                    ratio = A_t / A_l
                    if 0.5 <= ratio <= 2.0:
                        prediction = last_value * (1.0 + 0.5 * (ratio - 1.0))
                    else:
                        prediction = last_value
            else:
                # Long-lag regime: relative-seasonal persistence
                # Try 364-day offsets first
                target_52 = target_end_date - timedelta(days=364)
                last_52 = last_date - timedelta(days=364)

                A_t = find_nearest_value(df, target_52, max_days=7)
                A_l = find_nearest_value(df, last_52, max_days=7)

                # If either not found within 7 days, retry with 365-day offsets
                if A_t is None:
                    target_52_alt = target_end_date - timedelta(days=365)
                    A_t = find_nearest_value(df, target_52_alt, max_days=7)
                if A_l is None:
                    last_52_alt = last_date - timedelta(days=365)
                    A_l = find_nearest_value(df, last_52_alt, max_days=7)

                if A_t is not None and A_l is not None and A_l > 0:
                    s = A_t / A_l
                    s = max(0.5, min(4.0, s))
                    prediction = last_value * (1.0 + 0.25 * (s - 1.0))
                elif A_t is not None:
                    # A_t finite nonnegative but A_l missing or zero
                    prediction = 0.5 * last_value + 0.5 * A_t
                else:
                    # A_t missing: median of last 8 finite nonnegative admissions
                    last_8 = df["admissions"].tail(8).values
                    if len(last_8) > 0:
                        prediction = float(np.median(last_8))
                    else:
                        prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```