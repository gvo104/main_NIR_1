"""
Fresh-lag multi-week intensity ratio forecast for weekly NY influenza hospital admissions.

Mechanism: Instead of using a single-week ratio (last observation / its prior-year counterpart),
this method smooths the intensity ratio over the last up to 4 valid current/prior-year week pairs.
For each of the last 4 history rows, we find the prior-year counterpart (nearest date within 7 days
of d - 364 days) and compute the ratio v/prior. The smoothed ratio is the median of all valid ratios
(if at least 2 are available) or the most recent valid ratio (if only 1). This reduces single-week
noise while maintaining the seasonal target-analogue mechanism.

Stale-data fallback: If the last observation is more than 84 days before the target, we use a
simple seasonal fallback (prior-year value at target date, or last value if unavailable).

Applicability: Requires at least 2 years of history for prior-year matching. The 7-day tolerance
handles minor date misalignments.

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

    # Stale data fallback: if last observation is more than 84 days before target
    if days_to_target > 84:
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )
        if target_prior is not None:
            prediction = target_prior
        else:
            prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Fresh branch: collect last up to 4 history rows
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]

    # For each recent row, find prior-year counterpart and compute ratio
    valid_ratios = []  # list of (date, ratio) for chronological ordering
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
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Compute smoothed ratio
    if len(valid_ratios) >= 2:
        smoothed_ratio = float(np.median([r for _, r in valid_ratios]))
    else:
        # Use the last chronological valid ratio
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

    # Clamp to nonnegative finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
