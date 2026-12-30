

```python
"""
Single most-recent YoY ratio for short-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Helper find_analogue(date): lookup = date - 364 days; search exact match, else nearest within +/-14 days; return value or None.
5. If gap_days <= 28 (short-lag):
   - at = find_analogue(target_end_date)
   - al = find_analogue(last_obs_date)
   - If at is not None and al is not None and al > 0: forecast = last_obs * (at / al)
   - Elif at is not None: forecast = at
   - Else: forecast = last_obs
6. If gap_days > 28 (long-lag):
   - at = find_analogue(target_end_date)
   - If at is not None: forecast = max(last_obs, at)
   - Else: forecast = last_obs
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: The year-over-year ratio is non-stationary within a flu season. The most recent ratio
best captures the current level shift between this year and last year. The parent's median of 8
ratios introduces stale early-season information, explaining the regression from n010 (MAE 373)
to n022 (MAE 645). Using only the single most-recent ratio (as in n010) should restore performance.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days (52 weeks, preserves day-of-week),
    then searches for exact match or nearest within +/-14 days.
    Returns the admissions value as float, or None if no match found.
    """
    lookup = date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact = df[df["date"] == lookup]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback: search +/-14 days for nearest available date
    lower = lookup - pd.Timedelta(days=14)
    upper = lookup + pd.Timedelta(days=14)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - lookup).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: single most-recent YoY ratio
        at = find_analogue(df, target_end_date)
        al = find_analogue(df, last_obs_date)

        if at is not None and al is not None and al > 0:
            forecast = last_obs * (at / al)
        elif at is not None:
            forecast = at
        else:
            forecast = last_obs
    else:
        # Long lag: max of persistence and annual analogue
        at = find_analogue(df, target_end_date)

        if at is not None:
            forecast = max(last_obs, at)
        else:
            forecast = last_obs

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```