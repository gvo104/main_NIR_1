"""
Local median prior-year analogue for long lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. If history is empty, write 0.
  3. Compute last_date = max(date) and lag = (target_end_date - last_date).days.
  4. If lag <= 21: prediction = last observed value (persistence branch).
  5. If lag > 21 (long-lag branch):
     a. t_prior = target_end_date - 364 days.
     b. For window in [7, 14, 28] days:
        - Collect all admissions whose date is within +/-window of t_prior.
        - If nonempty, prediction = median of those admissions; stop.
     c. If no candidate found in 28-day window:
        - Collect admissions in the same calendar month and year as t_prior.
        - If nonempty, prediction = median of those.
     d. If still none:
        - prediction = value of the nearest observation to t_prior
          by absolute date difference.
     e. If no observations at all, prediction = 0.
  6. Clamp prediction to >= 0; replace nonfinite with 0.
  7. Write {"prediction": number} to ./working/prediction.json.

Rationale:
  The parent uses a single prior-year week (closest to t_prior within 7 days).
  Taking the median of a small window around t_prior reduces single-week noise.
  The expanding window (7 -> 14 -> 28) and month-level fallback prevent
  repeated constant forecasts (global median) while preserving the seasonal
  phase. The nearest-observation fallback ensures we always have a
  target-specific analogue rather than a generic global statistic.

Control trace:
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 21.
  t_prior = 2024-11-16 - 364 = 2023-11-18.
  Window 7: 2023-11-18 is in history with value 123.
  prediction = median([123]) = 123.
  Not driven by 2024-04-27=163 or 2023-04-29=37.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter to observations published by issue_date
    history = history[history["date"] <= issue_date].copy()

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        last = float(history.loc[history["date"].idxmax(), "admissions"])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Persistence branch
            prediction = last
        else:
            # Long-lag branch: local median prior-year analogue
            t_prior = target_end_date - pd.Timedelta(days=364)
            dates = history["date"]
            values = history["admissions"]

            prediction = None

            # Step 1: Expanding window around t_prior
            for window in [7, 14, 28]:
                mask = (dates - t_prior).abs() <= pd.Timedelta(days=window)
                if mask.any():
                    candidates = values[mask]
                    prediction = float(candidates.median())
                    break

            # Step 2: Same calendar month and year as t_prior
            if prediction is None:
                mask = (dates.dt.year == t_prior.year) & (
                    dates.dt.month == t_prior.month
                )
                if mask.any():
                    candidates = values[mask]
                    prediction = float(candidates.median())

            # Step 3: Nearest observation to t_prior
            if prediction is None:
                diffs = (dates - t_prior).abs()
                idx = diffs.idxmin()
                prediction = float(values.loc[idx])

            # Step 4: No observations (shouldn't happen since history is non-empty)
            if prediction is None:
                prediction = 0.0

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
