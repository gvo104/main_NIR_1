

```python
"""
Seasonal-persistence blend for long-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Retain only rows with date <= min(issue_date, target_end_date) to ensure
   no future or unreleased observations are used.
3. If no rows remain, write 0.0.
4. Compute lag_days = (target_end_date - last_date).days.
5. If lag_days <= 28: use the last retained observation's value (persistence).
6. If lag_days > 28:
   a. Compute target_ly = target_end_date - 364 days.
   b. Find the retained observation whose date is closest to target_ly;
      call its value seasonal_anchor.
   c. Let recent_level = last retained observation's value.
   d. If the closest observation to target_ly is within 42 days:
      pred = 0.5 * seasonal_anchor + 0.5 * recent_level
   e. Otherwise (fallback): pred = recent_level.
7. Clamp to nonnegative finite; write prediction.

Applicability: The short-lag branch (<=28 days) captures recent persistence.
The long-lag branch blends the seasonal anchor (last year's value near the
target week) with the most recent observation to account for year-to-year
differences in season severity. A pure seasonal anchor may overpredict when
the current season is milder, and a pure persistence value may underpredict
when the seasonal peak is approaching.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Filter: retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    # --- Edge case: no rows remain ---
    if len(df) == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    last_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: use the latest retained row's admission value
        pred = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: seasonal-persistence blend
        target_ly = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        seasonal_anchor = float(df["admissions"].iloc[idx])
        recent_level = float(df["admissions"].iloc[-1])

        if min_diff_days <= 42:
            pred = 0.5 * seasonal_anchor + 0.5 * recent_level
        else:
            # Fallback: no observation within 42 days of target_ly
            pred = recent_level

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```