

```python
"""
Multi-week smoothed ratio for short-lag weekly NY influenza hospital admissions.

Mechanism: When days_to_target <= 84 (short-lag branch), instead of using a
single-week ratio (last_value / base_prior), we average the ratio over the
last 3 weeks. For each of the last 3 rows, we find the nearest prior-year
value (date - 364 days) within 7 days. The smoothed ratio is
mean(current_3) / mean(prior_3), where prior_3 excludes missing values.
This reduces variance from single-week noise in the ratio estimate.

For days_to_target > 84 (stale branch), we use the prior-year analogue at
target_end_date - 364 days directly (same as parent).

Applicability: Requires at least 2 prior-year observations found for the
last 3 weeks and a valid target_prior for the multi-week branch. Falls back
to the parent's single-week ratio logic if fewer than 2 prior-year values
are found or target_prior is None. Final fallback is last_value.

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
        # Multi-week smoothed ratio branch (days_to_target <= 84)
        last_3 = history.tail(3)
        current_values = []
        prior_values = []

        for _, row in last_3.iterrows():
            current_values.append(float(row["admissions"]))
            prior_date = row["date"] - pd.Timedelta(days=364)
            prior_val = nearest_value(history, prior_date)
            if prior_val is not None:
                prior_values.append(prior_val)

        if len(prior_values) >= 2 and target_prior is not None:
            mean_current = np.mean(current_values)
            mean_prior = np.mean(prior_values)
            if mean_prior > 0:
                ratio = mean_current / mean_prior
                ratio = float(np.clip(ratio, 0.1, 10.0))
                prediction = ratio * target_prior
            else:
                # mean_prior is zero, fall back to single-week ratio
                base_prior_date = last_obs_date - pd.Timedelta(days=364)
                base_prior = nearest_value(history, base_prior_date)
                if base_prior is None or base_prior == 0 or target_prior is None:
                    prediction = last_value
                else:
                    ratio = last_value / base_prior
                    ratio = float(np.clip(ratio, 0.1, 10.0))
                    prediction = ratio * target_prior
        else:
            # Fallback to parent's single-week ratio logic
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