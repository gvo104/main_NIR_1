#!/usr/bin/env python3
"""
Seasonal Peak Ratio Scaling for Long-Lag Forecasts of weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Compute target_last_year = target_end_date - 364 days
- Find all rows with |date - target_last_year| <= 14 days
- If 2+ rows found: seasonal_analogue = mean of their admissions
- If exactly 1 row: seasonal_analogue = that row's value
- If 0 rows: has_analogue = False
- Short-lag (gap_days <= 28): prediction = 0.5 * last_obs_admissions + 0.5 * seasonal_analogue
- Long-lag (gap_days > 28):
  1. Compute seasonal_analogue as above
  2. Current-season window: most recent contiguous block of rows ending at last_obs_date
     that spans at least 13 weeks (91 days). Implementation: all rows with date >= last_obs_date - 91d.
  3. Previous-season window: contiguous block immediately before current-season window,
     spanning at least 13 weeks. Implementation: all rows with date in [prev_end - 91d, prev_end].
  4. current_peak = max admissions in current-season window
  5. prev_peak = max admissions in previous-season window
  6. If prev_peak > 0 and both windows have >= 4 rows: ratio = current_peak / prev_peak
  7. Else: ratio = 1.0 (no scaling)
  8. prediction = seasonal_analogue * ratio
- Fallback: if no rows within 14 days of target_last_year, use last_obs for short-lag and 0.0 for long-lag
- Clip to [0, infinity).

Applicability: In the long-lag regime (gap > 28 days), the target date is far in the future
relative to the last observation. The seasonal analogue from the previous year may not
reflect the current season's intensity. By scaling the seasonal analogue by the ratio of
current-season peak to previous-season peak, we capture level shifts between seasons,
reducing MAE on origins where the current season is stronger or weaker than last year.

Deviation from parent: The parent uses pure seasonal analogue for long-lag. This version
scales it by the peak ratio to account for inter-season intensity differences.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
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
            # Long-lag branch: seasonal analogue with peak ratio scaling
            if has_analogue:
                # Step 1: Find current-season window
                # Most recent contiguous block ending at last_obs_date, spanning >= 13 weeks (91 days)
                threshold_current = last_obs_date - pd.Timedelta(days=91)
                current_mask = history["date"] >= threshold_current
                current_indices = history.index[current_mask]

                if len(current_indices) >= 4:
                    current_peak = float(
                        history.loc[current_indices, "admissions"].max()
                    )

                    # Step 2: Find previous-season window
                    # Contiguous block immediately before current-season window, spanning >= 13 weeks
                    first_current_idx = current_indices[0]
                    if first_current_idx >= 1:
                        prev_end_idx = first_current_idx - 1
                        prev_end_date = history["date"].iloc[prev_end_idx]
                        threshold_prev = prev_end_date - pd.Timedelta(days=91)
                        prev_mask = (history["date"] >= threshold_prev) & (
                            history["date"] <= prev_end_date
                        )
                        prev_indices = history.index[prev_mask]

                        if len(prev_indices) >= 4:
                            prev_peak = float(
                                history.loc[prev_indices, "admissions"].max()
                            )
                            if prev_peak > 0:
                                ratio = current_peak / prev_peak
                            else:
                                ratio = 1.0
                        else:
                            ratio = 1.0
                    else:
                        ratio = 1.0
                else:
                    ratio = 1.0

                prediction = seasonal_analogue * ratio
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
