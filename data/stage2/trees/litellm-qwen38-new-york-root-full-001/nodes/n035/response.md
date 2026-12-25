

```python
"""
Window-averaged prior-year analogue for long-lag weekly NY influenza hospital admissions.

Mechanism: When the last released observation is more than 84 days before
target_end_date (stale branch), instead of using a single nearest prior-year
point, we average all history rows whose dates fall within ±14 days of
target_end_date - 364 days. This reduces sensitivity to a single week's value
and gives a more stable seasonal level for the 7 long-lag origins.

For origins with days_to_target <= 84, we use the parent's ratio-adjusted
seasonal forecast (ratio of last observed value to its prior-year analogue,
applied to the target's prior-year analogue).

Applicability: Requires at least one prior-year observation within ±14 days
of target_end_date - 364 days for the stale branch. Falls back to nearest
7-day window, then to last observed value if no rows exist.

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


def window_mean(history, target_date, window_days=14):
    """Return the mean of admissions for all history dates within ±window_days of target_date, or None."""
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (history["date"] >= lower) & (history["date"] <= upper)
    if not mask.any():
        return None
    return float(history.loc[mask, "admissions"].mean())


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
        # Stale branch: use window-averaged prior-year analogue
        window_avg = window_mean(history, target_prior_date, window_days=14)
        if window_avg is not None:
            prediction = window_avg
        else:
            # Fallback: nearest 7-day window
            target_prior = nearest_value(history, target_prior_date, window_days=7)
            if target_prior is not None:
                prediction = target_prior
            else:
                prediction = last_value
    else:
        # Ratio branch (parent logic)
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
```