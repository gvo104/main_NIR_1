

```python
"""
Single-week ratio for short-lag weekly NY influenza hospital admissions.

Mechanism: When days_to_target <= 84 (short-lag branch), compute the ratio
as last_value / base_prior, where base_prior is the nearest history value
to (last_obs_date - 364 days) within a 7-day window. The prediction is
ratio * target_prior, where target_prior is the nearest history value to
(target_end_date - 364 days) within a 7-day window. The ratio is clipped
to [0.1, 10.0] to guard against extreme values.

For days_to_target > 84 (stale branch), use target_prior directly, or
fall back to last_value if target_prior is unavailable.

This reverts the parent's 3-week smoothed ratio back to a single-week ratio,
which was shown to be more responsive during flu season ramp-up/decline and
achieved lower MAE (334 vs 394).

Applicability: Requires at least one prior-year observation within 7 days
of last_obs_date - 364d for the short-lag branch. Falls back to last_value
if base_prior is None, zero, or target_prior is None.

Deviation: None. Implements the direction exactly as specified.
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

    # Compute target_prior: nearest value at target_end_date - 364 days
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_value(history, target_prior_date)

    if days_to_target > 84:
        # Stale branch: use prior-year analogue directly
        if target_prior is not None:
            prediction = target_prior
        else:
            prediction = last_value
    else:
        # Single-week ratio branch (days_to_target <= 84)
        base_prior_date = last_obs_date - pd.Timedelta(days=364)
        base_prior = nearest_value(history, base_prior_date)

        if base_prior is None or base_prior == 0 or target_prior is None:
            prediction = last_value
        else:
            ratio = last_value / base_prior
            ratio = float(np.clip(ratio, 0.1, 10.0))
            prediction = ratio * target_prior

    write_prediction(prediction)


if __name__ == "__main__":
    main()
```