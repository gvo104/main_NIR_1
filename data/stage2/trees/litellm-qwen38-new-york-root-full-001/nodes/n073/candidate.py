"""
Season-peak-ratio calibration for stale branch of weekly NY influenza hospital admissions.

Mechanism: For origins where the last released observation is more than 84 days
before target_end_date (stale branch), we scale the prior-year target value by
a season peak ratio instead of using a window-averaged prior-year analogue.

The peak ratio is:
  peak_ratio = current_season_peak / prior_season_peak, clipped to [0.3, 3.0]

Season identification:
  - Current season: all rows after the minimum (trough) in the last 40 weeks.
  - Prior season: rows between a trough ~52 weeks before the current trough
    and the current trough. If no data exists near the expected prior trough
    date (e.g., history starts after that date), the start of history is used
    as the effective prior trough boundary.

Prediction: peak_ratio * target_prior, where target_prior is the nearest
history value within 7 days of (target_end_date - 364), widened to 14 days
if no match found.

For origins with days_to_target <= 84, the parent's ratio logic is preserved.

Fallback: If seasons cannot be identified (fewer than 4 weeks in either season)
or prior_peak == 0, use the parent's window_mean logic.

Deviation: When the expected prior trough date falls before the start of
available history, we use the first row of history as the prior season boundary
rather than failing. This is necessary because the 83-row history starts in
Oct 2022, while the prior trough for a summer-2023 current trough would be
in summer 2022.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(history, target_date, window_days=7):
    """Return the admissions value of the closest history date within window_days, or None."""
    diff = (history["date"] - target_date).abs()
    mask = diff <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(history.loc[closest_idx, "admissions"])


def window_mean(history, target_date, window_days=14):
    """Return the mean of admissions for all history dates within ±window_days of target_date, or None."""
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (history["date"] >= lower) & (history["date"] <= upper)
    if not mask.any():
        return None
    return float(history.loc[mask, "admissions"].mean())


def identify_seasons(history):
    """
    Identify current and prior flu seasons based on troughs.

    Returns (current_season_df, prior_season_df) or (None, None) if identification fails.
    """
    n = len(history)
    if n < 12:
        return None, None

    # Find current season trough: minimum in last 40 weeks
    lookback = 40
    start_idx = max(0, n - lookback)
    window = history.iloc[start_idx:]
    current_trough_idx = window["admissions"].idxmin()

    # Current season: all rows from the trough onwards
    current_season = history.iloc[current_trough_idx:]

    # Need at least 4 weeks in current season
    if len(current_season) < 4:
        return None, None

    # Find prior trough: approximately 52 weeks before current season start
    current_trough_date = history.loc[current_trough_idx, "date"]
    prior_trough_target_date = current_trough_date - pd.Timedelta(weeks=52)

    # Try to find a trough in a ±4 week window around the expected prior trough date
    lower = prior_trough_target_date - pd.Timedelta(weeks=4)
    upper = prior_trough_target_date + pd.Timedelta(weeks=4)
    mask = (history["date"] >= lower) & (history["date"] <= upper)

    if mask.any():
        window_masked = history[mask]
        prior_trough_idx = window_masked["admissions"].idxmin()
    else:
        # No data near expected prior trough; use start of history as boundary
        prior_trough_idx = 0

    if prior_trough_idx >= current_trough_idx:
        return None, None

    prior_season = history.iloc[prior_trough_idx:current_trough_idx]

    # Need at least 4 weeks in prior season
    if len(prior_season) < 4:
        return None, None

    return current_season, prior_season


def write_prediction(prediction):
    """Clamp to nonnegative finite and write prediction.json."""
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Compute target_prior_date
    target_prior_date = target_end_date - pd.Timedelta(days=364)

    if days_to_target > 84:
        # Stale branch: season-peak-ratio calibration
        current_season, prior_season = identify_seasons(history)

        if current_season is not None and prior_season is not None:
            current_peak = float(current_season["admissions"].max())
            prior_peak = float(prior_season["admissions"].max())

            if prior_peak > 0:
                peak_ratio = current_peak / prior_peak
                peak_ratio = float(np.clip(peak_ratio, 0.3, 3.0))

                # Find target_prior: nearest within 7 days, widen to 14
                target_prior = nearest_value(history, target_prior_date, window_days=7)
                if target_prior is None:
                    target_prior = nearest_value(
                        history, target_prior_date, window_days=14
                    )

                if target_prior is not None:
                    prediction = peak_ratio * target_prior
                else:
                    # Fallback to window mean
                    window_avg = window_mean(history, target_prior_date, window_days=14)
                    if window_avg is not None:
                        prediction = window_avg
                    else:
                        prediction = last_value
            else:
                # prior_peak == 0, fallback to parent's window_mean
                window_avg = window_mean(history, target_prior_date, window_days=14)
                if window_avg is not None:
                    prediction = window_avg
                else:
                    prediction = last_value
        else:
            # Seasons cannot be identified, fallback to parent's window_mean
            window_avg = window_mean(history, target_prior_date, window_days=14)
            if window_avg is not None:
                prediction = window_avg
            else:
                target_prior = nearest_value(history, target_prior_date, window_days=7)
                if target_prior is not None:
                    prediction = target_prior
                else:
                    prediction = last_value
    else:
        # Ratio branch (parent logic unchanged)
        base_prior_date = last_obs_date - pd.Timedelta(days=364)
        base_prior = nearest_value(history, base_prior_date, window_days=7)
        target_prior = nearest_value(history, target_prior_date, window_days=7)

        if base_prior is None or base_prior == 0 or target_prior is None:
            prediction = last_value
        else:
            ratio = last_value / base_prior
            ratio = float(np.clip(ratio, 0.1, 10.0))
            prediction = ratio * target_prior

    write_prediction(prediction)


if __name__ == "__main__":
    main()
