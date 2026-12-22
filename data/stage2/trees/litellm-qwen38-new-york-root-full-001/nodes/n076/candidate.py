"""
Stale prior-year anchor for long-lag origins with fresh-lag multi-week intensity ratio.

Mechanism:
- Fresh branch (days_to_target <= 84): Uses the parent's multi-week intensity ratio method.
  For each of the last 4 history rows, finds the prior-year counterpart and computes ratio.
  The smoothed (median) ratio is applied to the prior-year target value.

- Stale branch (days_to_target > 84): Uses a simple prior-year anchor.
  a) target_prior_date = target_end_date - 364 days
  b) Find the nearest history date within 7 days of target_prior_date (ties use the later date)
  c) Forecast that admissions value directly.
  Fallbacks: if history is empty, write 0; if no date matches within 7 days, write
  last_observed_value; if last_observed_value is missing or nonfinite, write 0;
  finally clamp to finite nonnegative.

Applicability: The stale branch requires at least one history observation within 7 days
of the prior-year target date; otherwise falls back to persistence.

Deviation: None. Implements the direction exactly as specified. The parent's peak-ratio
scaling (current_peak / prior_peak) is removed from the stale branch, replacing it with
a direct prior-year anchor value.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_date_value(history_dates, history_values, target_date, tolerance_days=7):
    """Find the value in history closest to target_date within tolerance_days.
    Ties (equal distance) use the later date. Returns None if no match found."""
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=tolerance_days)
    if not mask.any():
        return None
    # Among matching dates, find minimum absolute difference
    min_diff = diffs[mask].min()
    # Get all dates with this minimum difference
    tied_mask = mask & (diffs == min_diff)
    tied_dates = history_dates[tied_mask]
    # Pick the later date among ties
    later_date = tied_dates.max()
    idx = history_dates[history_dates == later_date].index[0]
    return float(history_values.loc[idx])


def write_prediction(prediction):
    """Clamp to nonnegative finite and write to output file."""
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    # Filter to observations published by issue_date
    history = (
        history[history["date"] <= issue_date]
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(history) == 0:
        write_prediction(0)
        return

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    if not np.isfinite(last_observed_value):
        write_prediction(0)
        return

    days_to_target = (target_end_date - last_obs_date).days

    # Stale data branch: if last observation is more than 84 days before target
    if days_to_target > 84:
        # Simple prior-year anchor: find nearest history date to target_end_date - 364d
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        if target_prior is None:
            # Fallback to last observed value
            write_prediction(last_observed_value)
            return

        write_prediction(target_prior)
        return

    # Fresh branch: collect last up to 4 history rows
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]

    # For each recent row, find prior-year counterpart and compute ratio
    valid_ratios = []
    for i in range(len(recent)):
        d = recent["date"].iloc[i]
        v = float(recent["admissions"].iloc[i])
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )
        if prior_val is not None and prior_val > 0:
            ratio_i = v / prior_val
            valid_ratios.append((d, ratio_i))

    # If no valid ratios, fall back to persistence
    if not valid_ratios:
        write_prediction(last_observed_value)
        return

    # Compute smoothed ratio
    if len(valid_ratios) >= 2:
        smoothed_ratio = float(np.median([r for _, r in valid_ratios]))
    else:
        smoothed_ratio = valid_ratios[-1][1]

    # Clip ratio to [0.1, 10]
    smoothed_ratio = float(np.clip(smoothed_ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = smoothed_ratio * target_prior

    write_prediction(prediction)


if __name__ == "__main__":
    main()
