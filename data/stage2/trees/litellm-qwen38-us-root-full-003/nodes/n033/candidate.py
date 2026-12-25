#!/usr/bin/env python3
"""
Multi-Week Seasonal Analogue Averaging for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Compute target_last_year = target_end_date - 364 days
- Find all rows with |date - target_last_year| <= 14 days
- If 2+ rows found: seasonal_analogue = mean of their admissions
- If exactly 1 row: seasonal_analogue = that row's value
- If 0 rows: has_analogue = False
- Short-lag (gap_days <= 28): prediction = 0.5 * last_obs_admissions + 0.5 * seasonal_analogue
- Long-lag (gap_days > 28): prediction = seasonal_analogue
- Fallback: if no rows within 14 days, use last_obs for short-lag and 0.0 for long-lag
- Clip to nonnegative finite.

Applicability: Week-to-week variability in flu admissions (e.g., 4387 vs 2776 between
consecutive weeks) makes a single-point seasonal analogue noisy. Averaging 2-3 nearby
weeks within a 14-day window of the annual analogue date produces a more stable
seasonal reference, reducing MAE variance across forecast origins.

Deviation from parent: The parent selects the single closest row to target_last_year.
This version averages all rows within 14 days of target_last_year, which smooths out
single-week noise (reporting delays, holiday effects) in the seasonal estimate.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Compute target last year date (364 days = 52 weeks, preserves day-of-week)
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find all rows within 14 days of target_last_year
        diffs = (history["date"] - target_last_year).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidate_indices = history.index[mask]

        if len(candidate_indices) >= 1:
            seasonal_analogue = float(
                history.loc[candidate_indices, "admissions"].mean()
            )
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: blend persistence and seasonal naive
            if has_analogue:
                prediction = 0.5 * last_obs_admissions + 0.5 * seasonal_analogue
            else:
                prediction = last_obs_admissions
        else:
            # Long-lag branch: pure seasonal analogue
            if has_analogue:
                prediction = seasonal_analogue
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
