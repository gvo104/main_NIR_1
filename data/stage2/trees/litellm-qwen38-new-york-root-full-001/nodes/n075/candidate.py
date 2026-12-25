"""
Season-total intensity ratio for stale origins.

Mechanism:
- If days_to_target <= 84: use the parent's fresh branch (most-recent ratio) unchanged.
- If days_to_target > 84: compute the ratio of total season admissions between the
  current and prior flu seasons, and scale the prior-year target value by this ratio.
  This integrates over the full season, reducing sensitivity to peak timing differences
  compared to a single-week ratio.

Season delineation:
- Flu seasons run from September 1 to the following August 31.
- Current season: Sep 1 of the appropriate year (same year if month >= 9, previous
  year otherwise) through last_obs_date.
- Prior season: Sep 1 of the year before current season start, through the day before
  current season starts.

Fallback: If either season has < 4 obs, total_prior <= 0, or target_prior is None,
use the parent's stale branch (target_prior if found, else last_observed_value).

Deviation: None. Implements the direction exactly as specified.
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


def write_prediction(prediction):
    """Clamp to nonnegative finite and write to output file."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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

    # Stale data branch: season-total intensity ratio
    if days_to_target > 84:
        # Delineate current season
        if last_obs_date.month >= 9:
            current_season_start = pd.Timestamp(year=last_obs_date.year, month=9, day=1)
        else:
            current_season_start = pd.Timestamp(
                year=last_obs_date.year - 1, month=9, day=1
            )

        current_start = max(current_season_start, history["date"].iloc[0])
        current_mask = (history["date"] >= current_start) & (
            history["date"] <= last_obs_date
        )
        current_season = history[current_mask]

        # Delineate prior season
        prior_season_start = pd.Timestamp(
            year=current_season_start.year - 1, month=9, day=1
        )
        prior_end = current_season_start - pd.Timedelta(days=1)
        prior_mask = (history["date"] >= prior_season_start) & (
            history["date"] <= prior_end
        )
        prior_season = history[prior_mask]

        total_current = float(current_season["admissions"].sum())
        total_prior = float(prior_season["admissions"].sum())

        # Find prior-year target value
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        # Check conditions for season-total ratio
        if (
            len(current_season) >= 4
            and len(prior_season) >= 4
            and total_prior > 0
            and target_prior is not None
        ):
            total_ratio = float(np.clip(total_current / total_prior, 0.2, 5.0))
            prediction = total_ratio * target_prior
        else:
            # Fallback: parent's stale branch
            if target_prior is not None:
                prediction = target_prior
            else:
                prediction = last_observed_value

        write_prediction(prediction)
        return

    # Fresh branch: use only the most recent valid ratio (parent logic unchanged)
    d = last_obs_date
    v = last_observed_value
    prior_date = d - pd.Timedelta(days=364)
    prior_val = nearest_date_value(history["date"], history["admissions"], prior_date)

    if prior_val is None or prior_val <= 0:
        write_prediction(last_observed_value)
        return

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

    write_prediction(prediction)


if __name__ == "__main__":
    main()
