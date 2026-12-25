"""
True multi-year ISO-week seasonal average for long-lag NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use persistence (last observed admissions value).
4. Else (long-lag branch):
   a. Compute target_iso_week = target_end_date.isocalendar()[1].
   b. For each row in history, compute its ISO week number.
   c. Select all rows where |row_iso_week - target_iso_week| <= 1.
   d. If at least 2 rows are found from >= 2 different calendar years:
      forecast = mean of their admissions.
   e. If fewer than 2 years are represented: fall back to parent's ±21-day window.
   f. If no observations match at all: fall back to median of all admissions.
5. Clip to nonnegative.

Deviation from parent: The parent uses a ±21-day window around (target_end_date - 364 days),
which only captures one year's observations (since years are 365 days apart). This implementation
pools observations from the same ISO week position across all available years, yielding more
data points and reducing variance for the 7 long-lag origins (161-203 day gaps).

No learned parameters; fully deterministic; runs in <1 second.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Persistence: use last observed value as forecast
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Long-lag branch: multi-year ISO-week seasonal average
        target_iso_week = target_end_date.isocalendar()[1]

        # Compute ISO week for each row
        iso_weeks = history["date"].apply(lambda d: d.isocalendar()[1])
        iso_years = history["date"].apply(lambda d: d.isocalendar()[0])

        # Select rows where |row_iso_week - target_iso_week| <= 1
        week_diff = (iso_weeks - target_iso_week).abs()
        mask_iso = week_diff <= 1

        if mask_iso.any():
            selected = history[mask_iso]
            selected_years = (
                selected["date"].apply(lambda d: d.isocalendar()[0]).unique()
            )

            if len(selected_years) >= 2 and len(selected) >= 2:
                # Multi-year: use mean of all matching observations
                forecast = float(selected["admissions"].mean())
            else:
                # Fewer than 2 years represented: fall back to parent's ±21-day window
                analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs = (history["date"] - analogue_date).abs()
                mask_21 = date_diffs <= pd.Timedelta(days=21)
                if mask_21.any():
                    forecast = float(history.loc[mask_21, "admissions"].mean())
                else:
                    mask_28 = date_diffs <= pd.Timedelta(days=28)
                    if mask_28.any():
                        idx_A = date_diffs.idxmin()
                        forecast = float(history.loc[idx_A, "admissions"])
                    else:
                        forecast = float(history["admissions"].median())
        else:
            # No ISO week match at all: fall back to parent's ±21-day window
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - analogue_date).abs()
            mask_21 = date_diffs <= pd.Timedelta(days=21)
            if mask_21.any():
                forecast = float(history.loc[mask_21, "admissions"].mean())
            else:
                mask_28 = date_diffs <= pd.Timedelta(days=28)
                if mask_28.any():
                    idx_A = date_diffs.idxmin()
                    forecast = float(history.loc[idx_A, "admissions"])
                else:
                    forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
