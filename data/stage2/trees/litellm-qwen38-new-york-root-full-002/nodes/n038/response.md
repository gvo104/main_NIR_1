

```python
"""
Multi-ratio smoothed seasonal forecast for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) For each of the last min(3, len(history)) observations, compute its
     52-week-prior date (obs_date - 364 days).
  b) For each, find the closest observation within 28 days. If found and
     prior_val > 0, compute ratio_i = obs_val / prior_val.
  c) Let valid_ratios be the list of successfully computed ratios.
  d) If len(valid_ratios) >= 1: mean_ratio = mean(valid_ratios). Find
     target_val (closest obs to target_end_date - 364 days within 28 days).
     forecast = mean_ratio * target_val.
  e) Fallback: if no valid ratios or target_val not found, use persistence
     (forecast = last_obs).
- If h > 4 (long-lag): use the parent's annual analogue logic (closest obs to
  target_end_date - 364 days; fallback to median if none within 28 days).
- Clip forecast to max(0, forecast). Write to ./working/prediction.json.

Rationale: Averaging the year-over-year ratio across the last 2-3 observations
reduces single-observation noise and produces a more stable short-lag forecast,
particularly when individual weeks show high variance (e.g., 55 vs 15 in
consecutive weeks). The parent's single-ratio method may over- or under-estimate
the true seasonal ratio if either point is noisy.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(history_dates, history_values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (history_dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(history_values[idx]), True
    return None, False


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        admissions = history["admissions"].values.astype(float)
        dates = history["date"]

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: multi-ratio smoothed seasonal forecast
            n_recent = min(3, len(history))
            valid_ratios = []

            for i in range(len(history) - n_recent, len(history)):
                obs_date = history["date"].iloc[i]
                obs_val = float(history["admissions"].iloc[i])
                prior_date = obs_date - pd.Timedelta(days=364)
                prior_val, prior_found = find_closest_obs(
                    dates, admissions, prior_date, max_days=28
                )
                if prior_found and prior_val > 0:
                    valid_ratios.append(obs_val / prior_val)

            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            if len(valid_ratios) >= 1 and target_found:
                mean_ratio = float(np.mean(valid_ratios))
                forecast = mean_ratio * target_val
            else:
                # Fallback to persistence
                forecast = last_obs
        else:
            # Long-lag: annual analogue (parent logic)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```