

```python
#!/usr/bin/env python3
"""
Long-lag level-shifted seasonal analogue for weekly California influenza
hospital admissions.

Mechanism:
- Short-lag (gap_days <= 28): forecast = last_admissions (unchanged from parent).
- Long-lag (gap_days > 28):
  1. Compute analogue_date = target_end_date - 364 days.
     Select the nearest history row within +/-14 days as S (seasonal analogue).
     If no row within +/-14 days, fall back to median of last 4, then last_val, then 0.
  2. Compute prior_spring_date = last_date - 364 days.
     Select the nearest history row within +/-14 days as P (prior spring level).
  3. Let C = last_val (current spring level).
  4. If P is found and finite: forecast = S + 0.25 * (C - P).
     If P is missing or nonfinite: forecast = S.
- Clip to max(0, forecast). Ensure finite.

Rationale: When the current spring level is above the same prior-year spring
week, the prior-year fall analogue is likely biased low for the current season.
Adding a damped difference (weight 0.25) between current and prior spring
levels corrects year-to-year level shifts while preserving the seasonal
analogue as the main anchor.

Control check: gap=203, S=360 (2023-11-18), C=151 (2024-04-27),
P=26 (2023-04-29) => forecast = 360 + 0.25*(151-26) = 391.25.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest(df, target_date, window_days=14):
    """Find the nearest row to target_date within window_days.
    Returns (admissions_value, date) or (None, None) if no match.
    Ties broken by earlier date.
    """
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=window_days)
    selected = df.loc[mask].copy()
    if len(selected) == 0:
        return None, None
    selected["diff"] = (selected["date"] - target_date).abs()
    selected = selected.sort_values(["diff", "date"]).reset_index(drop=True)
    return float(selected["admissions"].iloc[0]), selected["date"].iloc[0]


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")

    # Coerce admissions to float and drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    # Keep rows with date <= issue_date when issue_date is present
    if issue_date is not None:
        issue_ts = pd.Timestamp(issue_date)
        df = df[df["date"] <= issue_ts].reset_index(drop=True)

    # If no valid rows remain
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    last_admissions = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: use last observation (parent behavior unchanged)
        forecast = last_admissions
    else:
        # Long-lag: level-shifted seasonal analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Step 1: Find S (seasonal analogue)
        S_val, S_date = find_nearest(df, analogue_date, window_days=14)

        if S_val is None:
            # Fallback: median of last 4, then last_val, then 0
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions
        else:
            # Step 2: Find P (prior spring level)
            prior_spring_date = last_date - pd.Timedelta(days=364)
            P_val, P_date = find_nearest(df, prior_spring_date, window_days=14)

            # Step 3: C = current spring level = last_val
            C = last_admissions

            # Step 4: Apply level shift
            if P_val is not None and np.isfinite(P_val) and np.isfinite(C):
                forecast = S_val + 0.25 * (C - P_val)
            else:
                forecast = S_val

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```