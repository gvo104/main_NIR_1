"""
Peak-to-peak intensity ratio for stale origins in weekly NY influenza hospital admissions.

Mechanism:
- For fresh origins (days_to_target <= 84): uses the parent's most-recent-ratio approach
  (ratio of last observation to its prior-year counterpart, applied to the prior-year
  target value).
- For stale origins (days_to_target > 84): computes a peak-to-peak ratio between the
  current and prior flu seasons, then scales the prior-year target value by this ratio.
  This captures inter-year intensity shifts that the parent's plain seasonal naive
  (ratio=1) misses.

Season delineation:
- If last_obs_date is in months 1-6, the current flu season started in the previous year
  (Sep 1 of year-1). If in months 7-12, it started in the same year (Sep 1 of year).
- Current season: rows from max(Sep 1 of season_start_year, history_start) through last_obs_date.
- Prior season: rows from Sep 1 of (season_start_year - 1) through the day before
  current_season_start.

Deviation from direction wording: The direction says "Sep 1 of the year containing
last_obs_date," but when last_obs_date is in the first half of the calendar year (e.g.,
April 2024), Sep 1 of that year is in the future. The correct interpretation is the
flu season start year, which is year-1 for months 1-6 and year for months 7-12.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_date_value(history_dates, history_values, target_date, tolerance_days=7):
    """Find the value in history closest to target_date within tolerance_days.
    Returns None if no match found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = diffs[mask].idxmin()
        return float(history_values.loc[idx])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    if days_to_target <= 84:
        # Fresh branch: use only the most recent valid ratio (parent logic)
        d = last_obs_date
        v = last_observed_value
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )

        if prior_val is None or prior_val <= 0:
            prediction = last_observed_value
        else:
            ratio = v / prior_val
            ratio = float(np.clip(ratio, 0.1, 10.0))
            target_prior_date = target_end_date - pd.Timedelta(days=364)
            target_prior = nearest_date_value(
                history["date"], history["admissions"], target_prior_date
            )
            if target_prior is None:
                prediction = last_observed_value
            else:
                prediction = ratio * target_prior
    else:
        # Stale branch: peak-to-peak intensity ratio
        # Determine the flu season start year for the season containing last_obs_date
        if last_obs_date.month <= 6:
            season_start_year = last_obs_date.year - 1
        else:
            season_start_year = last_obs_date.year

        current_season_start = pd.Timestamp(year=season_start_year, month=9, day=1)
        history_start = history["date"].iloc[0]
        current_season_start_eff = max(current_season_start, history_start)

        # Current season: from effective start through last_obs_date
        current_season_mask = (history["date"] >= current_season_start_eff) & (
            history["date"] <= last_obs_date
        )
        current_season = history[current_season_mask]

        # Prior season: from Sep 1 of prior year through day before current_season_start
        prior_season_start_year = season_start_year - 1
        prior_season_start = pd.Timestamp(year=prior_season_start_year, month=9, day=1)
        prior_season_end = current_season_start - pd.Timedelta(days=1)

        prior_season_mask = (history["date"] >= prior_season_start) & (
            history["date"] <= prior_season_end
        )
        prior_season = history[prior_season_mask]

        # Compute peak ratio if conditions are met
        peak_ratio = None
        if len(current_season) >= 4 and len(prior_season) >= 4:
            peak_current = float(current_season["admissions"].max())
            peak_prior = float(prior_season["admissions"].max())
            if peak_prior > 0:
                peak_ratio = float(np.clip(peak_current / peak_prior, 0.2, 5.0))

        # Find target_prior (prior-year value at target date)
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        # Apply peak ratio or fall back
        if peak_ratio is not None and target_prior is not None:
            prediction = peak_ratio * target_prior
        elif target_prior is not None:
            prediction = target_prior
        else:
            prediction = last_observed_value

    # Clamp to nonnegative finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
