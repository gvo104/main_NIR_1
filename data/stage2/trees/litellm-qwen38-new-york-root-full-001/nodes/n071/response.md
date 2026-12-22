

```python
"""
Two-week ratio trend extrapolation for short-lag weekly NY influenza hospital admissions.

Mechanism: When days_to_target <= 84 (short-lag branch), we compute the ratio
between current and prior-year admissions for the last two weeks, then linearly
extrapolate the ratio trend to the target week.

Steps:
1. ratio_last = last_value / nearest_value(history, last_obs_date - 364d, window=7d)
2. ratio_prev = prev_value / nearest_value(history, prev_obs_date - 364d, window=7d),
   where prev_obs is the second-to-last row.
3. If both denominators > 0 and target_prior is not None:
   extrapolated_ratio = 2*ratio_last - ratio_prev, clip to [0.1, 10.0],
   prediction = extrapolated_ratio * target_prior
4. If either prior-year value is missing or zero (but target_prior is valid):
   fall back to single-week ratio (ratio_last * target_prior, clipped).
5. If target_prior is None: fall back to last_value.

Stale branch (days_to_target > 84): use target_prior directly, or last_value.

Applicability: Requires at least 1 row in history. Deterministic; no randomness.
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
        # Short-lag branch: two-week ratio trend extrapolation
        # Step 1: compute ratio_last
        base_prior_date = last_obs_date - pd.Timedelta(days=364)
        base_prior = nearest_value(history, base_prior_date)

        if base_prior is None or base_prior == 0:
            # Cannot compute ratio_last; fall back to last_value
            prediction = last_value
        else:
            ratio_last = last_value / base_prior

            # Step 2: compute ratio_prev from second-to-last row
            if len(history) >= 2:
                prev_obs_date = history["date"].iloc[-2]
                prev_value = float(history["admissions"].iloc[-2])
                prev_prior_date = prev_obs_date - pd.Timedelta(days=364)
                prev_prior = nearest_value(history, prev_prior_date)
            else:
                prev_prior = None

            if prev_prior is not None and prev_prior > 0 and target_prior is not None:
                # Step 3: both ratios valid, linearly extrapolate
                ratio_prev = prev_value / prev_prior
                extrapolated_ratio = 2.0 * ratio_last - ratio_prev
                extrapolated_ratio = float(np.clip(extrapolated_ratio, 0.1, 10.0))
                prediction = extrapolated_ratio * target_prior
            elif target_prior is not None:
                # Step 4: fall back to single-week ratio
                ratio = float(np.clip(ratio_last, 0.1, 10.0))
                prediction = ratio * target_prior
            else:
                # Step 5: target_prior is None, fall back to last_value
                prediction = last_value

    write_prediction(prediction)


if __name__ == "__main__":
    main()
```