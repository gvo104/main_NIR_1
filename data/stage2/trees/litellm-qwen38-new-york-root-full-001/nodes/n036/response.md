

```python
"""
Most-recent-ratio seasonal forecast for weekly NY influenza hospital admissions.

Mechanism: Uses only the most recent valid current/prior-year ratio to project
the prior-year value at the target date. Specifically:
1. Take the last history row (most recent observation).
2. Find its prior-year counterpart (nearest date within 7 days of last_obs_date - 364d).
3. If found and prior_val > 0, compute ratio = last_val / prior_val, clipped to [0.1, 10].
4. Find target_prior = value at nearest date within 7 days of target_end_date - 364d.
5. prediction = ratio * target_prior.

Stale-data fallback: If the last observation is more than 84 days before the target,
use the prior-year value at the target date (or last observed value if unavailable).

Fallback: If no valid ratio (prior_val is None or 0), use persistence (last observed value).

Deviation: None. Implements the direction exactly as specified. The key change from the
parent (n017) is replacing the median-of-4-ratios with the single most recent ratio,
which avoids diluting the current seasonal signal with stale ratios from earlier in the season.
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

    # Fresh branch: use only the most recent valid ratio
    d = last_obs_date
    v = last_observed_value
    prior_date = d - pd.Timedelta(days=364)
    prior_val = nearest_date_value(
        history["date"], history["admissions"], prior_date
    )

    if prior_val is None or prior_val <= 0:
        # Fallback to persistence
        prediction = last_observed_value
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    ratio = v / prior_val
    ratio = float(np.clip(ratio, 0.1, 10.0))

    # Find target_prior
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = nearest_date_value(
        history["date"], history["admissions"], target_prior_date
    )

    if target_prior is None:
        prediction = last_observed_value
    else:
        prediction = ratio * target_prior

    # Clamp to nonnegative finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```