

```python
"""
Fresh latest-pair seasonal ratio for short-lag origins with peak-ratio scaling for stale origins.

Mechanism:
- Fresh branch (days_to_target <= 84): Uses the most recent valid current/prior-year pair
  to compute a seasonal ratio. Scans from most recent to oldest history row, finds the
  first row whose prior-year counterpart (d - 364 days) is within 7 days of an observed
  history date AND whose prior-year value is at least 5. The ratio is clipped to [0.1, 10]
  and applied to target_prior (nearest history value within 7 days of target_end_date - 364d).
  Fallbacks: if no such row exists, use median of all valid ratios with prior_value >= 5;
  if none, use last_observed_value.

- Stale branch (days_to_target > 84): Uses peak-ratio seasonal scaling (unchanged from parent).

Applicability: Requires at least 2 years of history for prior-year matching in the fresh
branch. The stale branch requires at least 4 rows in the current season window.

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

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    # Filter to only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_observed_value = float(history["admissions"].iloc[-1])

    days_to_target = (target_end_date - last_obs_date).days

    # Stale data branch: if last observation is more than 84 days before target
    if days_to_target > 84:
        n = len(history)

        # Current season window: last 30 weeks (or all if fewer)
        current_window_size = min(30, n)
        current_window = history.iloc[-current_window_size:]

        # Check if current season window has enough rows
        if len(current_window) < 4:
            write_prediction(last_observed_value)
            return

        # Prior season window: 30 weeks immediately before the current season window
        prior_end = n - current_window_size
        prior_start = max(0, prior_end - 30)

        prior_window = history.iloc[prior_start:prior_end]

        if len(prior_window) < 1:
            write_prediction(last_observed_value)
            return

        current_peak = float(current_window["admissions"].max())
        prior_peak = float(prior_window["admissions"].max())

        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = nearest_date_value(
            history["date"], history["admissions"], target_prior_date
        )

        if target_prior is None:
            write_prediction(last_observed_value)
            return

        if prior_peak > 0:
            intensity_ratio = current_peak / prior_peak
            intensity_ratio = float(np.clip(intensity_ratio, 0.2, 5.0))
            prediction = intensity_ratio * target_prior
        else:
            prediction = target_prior

        write_prediction(prediction)
        return

    # Fresh branch: latest-pair seasonal ratio
    # Find target_prior: nearest value within 7 days of target_end_date - 364d
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )
    if target_prior is None:
        target_prior = last_observed_value

    # Scan from most recent to oldest, find first valid pair
    # Valid: counterpart (d - 364 days) is within 7 days of an observed history date
    # AND prior-year value is at least 5
    all_valid_ratios = []
    latest_ratio = None

    for i in range(len(history) - 1, -1, -1):
        d = history["date"].iloc[i]
        v = float(history["admissions"].iloc[i])
        prior_date = d - pd.Timedelta(days=364)
        prior_val = nearest_date_value(
            history["date"], history["admissions"], prior_date
        )
        if prior_val is not None and prior_val >= 5:
            ratio_i = v / prior_val
            all_valid_ratios.append(ratio_i)
            if latest_ratio is None:
                latest_ratio = ratio_i
                break  # Most recent valid pair found

    if latest_ratio is not None:
        ratio = float(np.clip(latest_ratio, 0.1, 10.0))
        prediction = ratio * target_prior
    elif len(all_valid_ratios) >= 1:
        # Fallback: median of all valid ratios (shouldn't normally trigger)
        ratio = float(np.median(all_valid_ratios))
        ratio = float(np.clip(ratio, 0.1, 10.0))
        prediction = ratio * target_prior
    else:
        prediction = last_observed_value

    write_prediction(prediction)


if __name__ == "__main__":
    main()
```