"""
Season Exit-Rate Calibration for Long Lag.

Mechanism:
- For target_lag_days <= 30 (short lag): seasonal ratio scaling (parent logic unchanged)
  - analogue_at_target = admissions closest to (target_end_date - 365d)
  - analogue_at_last = admissions closest to (last_date - 365d)
  - If analogue_at_last > 5: prediction = last_obs * (analogue_at_target / analogue_at_last)
  - Else: prediction = analogue_at_target

- For target_lag_days > 30 (long lag):
  1. Current season window: [Oct 1 of (last_date.year - 1), last_date]
  2. Last-year season window: same window shifted back 365 days
  3. current_tail = mean of the last min(8, len) rows in current_season_rows
  4. last_tail = mean of the last min(8, len) rows in last_year_season_rows
  5. If last_tail > 5: calibration = current_tail / last_tail; else calibration = 1.0
  6. If either window has zero rows: calibration = 1.0
  7. analogue_at_target = admissions of row closest to (target_end_date - 365d)
  8. prediction = analogue_at_target * calibration

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale: The parent's full-season mean (MAE 283.10) uses the entire season as the
calibration signal. The tail weeks (the declining phase) capture the season's exit
velocity, which may better predict the next season's entry level. By focusing on the
last 8 weeks of each season, we get a signal that reflects how activity was winding
down, potentially correlating with the buildup rate of the upcoming season.

Check trace (n037-d001):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 days > 30
  Current season: 2023-10-01 to 2024-04-27
  Last-year season: 2022-10-01 to 2023-04-27
  current_tail = mean of last 8 rows in [2023-10-01, 2024-04-27]
  last_tail = mean of last 8 rows in [2022-10-01, 2023-04-27]
  analogue_at_target: closest to 2023-11-16 -> 2023-11-18 -> 72
  prediction = 72 * (current_tail / last_tail)
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date."""
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: seasonal ratio scaling (parent logic unchanged)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            prediction = last_obs * (analogue_at_target / analogue_at_last)
        else:
            # Zero/small denominator fallback
            prediction = analogue_at_target
    else:
        # Long lag (> 30 days): season exit-rate (tail) calibration
        # Define current season window: Oct 1 of (last_date.year - 1) through last_date
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        # Define last-year season window: same window shifted back 365 days
        last_year_season_start = current_season_start - pd.Timedelta(days=365)
        last_year_season_end = current_season_end - pd.Timedelta(days=365)

        # Filter rows in each window
        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        last_year_mask = (df["date"] >= last_year_season_start) & (
            df["date"] <= last_year_season_end
        )

        current_season_rows = df[current_season_mask].reset_index(drop=True)
        last_year_rows = df[last_year_mask].reset_index(drop=True)

        # Compute calibration factor from tail (last 8 weeks) mean ratio
        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            tail_len = 8
            current_tail_rows = current_season_rows.iloc[
                -min(tail_len, len(current_season_rows)) :
            ]
            last_tail_rows = last_year_rows.iloc[-min(tail_len, len(last_year_rows)) :]

            current_tail = float(current_tail_rows["admissions"].mean())
            last_tail = float(last_tail_rows["admissions"].mean())

            if last_tail > 5:
                calibration = current_tail / last_tail
            else:
                calibration = 1.0
        else:
            # Fallback: either season window has no rows
            calibration = 1.0

        # Annual analogue at target date
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        prediction = analogue_at_target * calibration

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
