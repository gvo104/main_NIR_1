

```python
"""
Peak-ratio scaled seasonal analog for long-lag origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 21: forecast = y_last (persistence).
  7. If gap_days > 21 (long-lag):
     a. anchor = target_end_date - 364 days. Find row closest to anchor
        within +/-7 days. If found, analog = that row's admissions.
        If not found, forecast = y_last (persistence fallback).
     b. current_season_peak = max admissions in last min(30, len(df)) rows.
     c. last_year_window = rows with date in [target_end_date - 728,
        target_end_date - 364]. last_year_peak = max admissions in that
        window, or None if no rows fall in the window.
     d. If both peaks are valid (> 0):
        ratio = current_season_peak / last_year_peak
        If 0.3 <= ratio <= 5.0: scale = 1 + 0.3*(ratio - 1);
            forecast = analog * scale
        Else: forecast = analog (ratio out of sane range, no scaling)
     e. If either peak is invalid (None or <= 0): forecast = analog.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  For long-lag origins where the last observation is more than 3 weeks before
  the target week, the previous year's value at the same calendar week (364
  days prior, preserving Saturday alignment) provides a strong seasonal
  reference. However, when the current season's peak intensity differs from
  last year's, the raw analog is biased. The damped peak ratio correction
  (damping factor 0.3) adjusts for inter-season intensity differences while
  remaining conservative to avoid overcorrection.

Deviation from parent:
  The parent used the raw 364-day-prior seasonal analog without any scaling.
  This implementation adds a peak-ratio scaling factor to correct for cases
  where the current season is notably stronger or weaker than the previous
  year's season, which is expected to reduce MAE on long-lag origins where
  seasonal intensity varies year-over-year.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 21:
            forecast = y_last
        else:
            # Seasonal analog: target_end_date minus 364 days (exactly 52 weeks)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=7)

            if not mask.any():
                # Fallback to persistence if no seasonal analog available
                forecast = y_last
            else:
                closest_idx = date_diffs[mask].idxmin()
                analog = float(df.loc[closest_idx, "admissions"])

                # Compute current_season_peak: max in last min(30, len(df)) rows
                n_recent = min(30, len(df))
                current_season_peak = float(df["admissions"].iloc[-n_recent:].max())

                # Compute last_year_window: rows in [target_end_date - 728, target_end_date - 364]
                window_start = target_end_date - pd.Timedelta(days=728)
                window_end = target_end_date - pd.Timedelta(days=364)
                window_mask = (df["date"] >= window_start) & (df["date"] <= window_end)

                if window_mask.any():
                    last_year_peak = float(df.loc[window_mask, "admissions"].max())
                else:
                    last_year_peak = None

                # Apply peak-ratio scaling
                if (
                    last_year_peak is not None
                    and last_year_peak > 0
                    and current_season_peak > 0
                ):
                    ratio = current_season_peak / last_year_peak
                    if 0.3 <= ratio <= 5.0:
                        scale = 1.0 + 0.3 * (ratio - 1.0)
                        forecast = analog * scale
                    else:
                        forecast = analog
                else:
                    forecast = analog

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```