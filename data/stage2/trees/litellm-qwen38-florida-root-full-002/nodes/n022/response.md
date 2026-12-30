

```python
"""
Median multi-week YoY scale for short-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Helper find_analogue(date): compute lookup = date - 364 days (52 weeks, preserves day-of-week).
   Search history for exact date match; if not found, search within +/-14 days for nearest.
   Return admissions value or None.
5. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - For each of the last min(8, len(df)) weeks in history, compute al_i = find_analogue(date_i).
   - For weeks where al_i is not None and al_i > 0, compute r_i = obs_i / al_i.
   - If at is not None and len(valid_ratios) >= 2: scale = median(valid_ratios); forecast = at * scale.
   - If at is not None and len(valid_ratios) == 1: forecast = last_obs * (at / al) [parent fallback].
   - If at is None or no valid ratios: forecast = last_obs.
6. Long lag (gap_days > 28):
   - at = find_analogue(target_end_date)
   - If at is not None: forecast = max(last_obs, at)
   - Otherwise: forecast = last_obs
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: The parent computes forecast = last_obs * (at/al) using a single ratio from the most
recent week. When al is small (early/late season), this ratio is highly variable. Using the
median of up to 8 recent week-over-year ratios stabilizes the seasonal adjustment factor,
reducing sensitivity to a single noisy observation.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import numpy as np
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
        # Short lag: median multi-week YoY scale
        at = find_analogue(df, target_end_date)

        # Collect ratios from the last min(8, len(df)) weeks
        n_weeks = min(8, len(df))
        recent = df.iloc[-n_weeks:]

        valid_ratios = []
        for _, row in recent.iterrows():
            al_i = find_analogue(df, row["date"])
            if al_i is not None and al_i > 0:
                r_i = float(row["admissions"]) / al_i
                valid_ratios.append(r_i)

        if at is not None and len(valid_ratios) >= 2:
            scale = float(np.median(valid_ratios))
            forecast = at * scale
        elif at is not None and len(valid_ratios) == 1:
            # Parent fallback: single ratio from last observed week
            al = find_analogue(df, last_obs_date)
            if al is not None and al > 0:
                forecast = last_obs * (at / al)
            else:
                forecast = last_obs
        else:
            # No analogue for target or insufficient ratios: persistence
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