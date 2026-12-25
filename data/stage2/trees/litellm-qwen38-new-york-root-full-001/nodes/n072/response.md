

```python
"""
Recency-weighted multi-point ratio for short-lag branch, with window-averaged
prior-year analogue for long-lag branch.

Mechanism:
- For origins with days_to_target <= 84 (short-lag branch): Instead of using a
  single-point ratio (last_value / prior_year_at_last_obs), we compute ratios
  for each history row in the last 84 days where both the current value and
  its prior-year counterpart (within 7 days) exist and are positive. We then
  apply exponential decay weighting (half-life of 4 weeks) to get a more stable
  intensity estimate. The weighted average ratio is applied to the target's
  prior-year analogue.

- For origins with days_to_target > 84 (stale branch): We use the parent's
  window-averaged logic (mean of history rows within ±14 days of
  target_end_date - 364 days), with fallback to nearest 7-day point, then
  last observed value.

Applicability: Requires at least 3 valid ratios in the last 84 days for the
short-lag branch; otherwise falls back to the parent's single-point ratio.
Requires at least one prior-year observation within ±14 days of
target_end_date - 364 days for the stale branch.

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
        # Short-lag branch: recency-weighted multi-point ratio
        # Step a-b: For each history row in the last 84 days, compute prior-year ratio
        cutoff_date = last_obs_date - pd.Timedelta(days=84)
        recent_mask = history["date"] >= cutoff_date
        recent_history = history[recent_mask].reset_index(drop=True)

        ratios = []
        ratio_dates = []

        for i in range(len(recent_history)):
            row_date = recent_history["date"].iloc[i]
            current_value = float(recent_history["admissions"].iloc[i])
            prior_year_date = row_date - pd.Timedelta(days=364)

            # Find nearest history row to prior_year_date within 7 days
            prior_value = nearest_value(history, prior_year_date, window_days=7)
            if prior_value is not None and prior_value > 0:
                ratio = current_value / prior_value
                ratios.append(ratio)
                ratio_dates.append(row_date)

        # Step d: If fewer than 3 valid ratios, fall back to parent's single-point ratio
        if len(ratios) < 3:
            base_prior_date = last_obs_date - pd.Timedelta(days=364)
            base_prior = nearest_value(history, base_prior_date, window_days=7)
            target_prior = nearest_value(history, target_prior_date, window_days=7)

            if base_prior is None or base_prior == 0 or target_prior is None:
                prediction = last_value
            else:
                ratio = last_value / base_prior
                ratio = float(np.clip(ratio, 0.1, 10.0))
                prediction = ratio * target_prior
        else:
            # Step e: Apply exponential decay weighting
            # age_weeks_i is the age in weeks from the most recent valid ratio
            most_recent_ratio_date = max(ratio_dates)
            weights = []
            for rd in ratio_dates:
                age_weeks = (most_recent_ratio_date - rd).days / 7.0
                w = np.exp(-np.log(2) * age_weeks / 4.0)
                weights.append(w)

            # Step f: Compute weighted average ratio
            weights = np.array(weights)
            ratios_arr = np.array(ratios)
            weighted_avg_ratio = float(np.sum(weights * ratios_arr) / np.sum(weights))

            # Step g: Clip to [0.1, 10.0]
            weighted_avg_ratio = float(np.clip(weighted_avg_ratio, 0.1, 10.0))

            # Step h: Find target_prior
            target_prior = nearest_value(history, target_prior_date, window_days=7)
            if target_prior is None:
                prediction = last_value
            else:
                # Step i: prediction = weighted_avg_ratio * target_prior
                prediction = weighted_avg_ratio * target_prior

    write_prediction(prediction)


if __name__ == "__main__":
    main()
```