

```python
"""
Multi-week median ratio for short lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21:
     a. Find p_target = observation closest to (target_end_date - 364 days) within 7-day window.
        If not found, prediction = last (persistence fallback).
     b. For each offset in [0, 7, 14, 21] days from last_date:
        - week_date = last_date - offset
        - Find obs_i: value at week_date (closest within 3 days). If not found, skip.
        - Find p_obs_i: value at (week_date - 364d) (closest within 7 days). If not found or <= 0, skip.
        - ratio_i = obs_i / p_obs_i
     c. If >= 2 valid ratios: median_ratio = median(ratios); clip to [0.1, 10.0];
        prediction = p_target * median_ratio.
     d. If < 2 valid ratios: fall back to parent's single-ratio:
        if p_last found and > 0, prediction = p_target * clip(last/p_last, 0.1, 10);
        else prediction = last.
  4. If lag > 21: plain seasonal naive (p_target if found, else median of all admissions).
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  The parent computes one ratio from one prior-year data point (last/p_last). When the
  prior-year value at p_last is atypical (e.g., a reporting gap producing an unusually
  low value), the single ratio is distorted. Using the median of 3-4 weekly ratios
  reduces this variance, improving MAE on the short-lag origins where the ratio
  mechanism dominates the score.

Control trace:
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 <= 21.
  p_target: closest to 2023-11-25 -> found with value 178.
  Ratios (offsets 0, 7, 14, 21):
    offset 0: obs=55 (2024-11-09), p_obs=88 (2023-11-11) -> ratio=0.625
    offset 7: obs=15 (2024-11-02), p_obs at ~2023-11-04 -> ratio depends on data
    offset 14: obs=7 (2024-10-26), p_obs at ~2023-10-28 -> ratio depends on data
    offset 21: obs=5 (2024-10-19), p_obs at ~2023-10-21 -> ratio depends on data
  If >= 2 valid ratios: prediction = 178 * median(ratios) clipped to [0.1, 10].
  If only 1 valid ratio: fall back to parent: 178 * 0.625 = 111.25.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns (found: bool, value: float or None).
    """
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return False, None
    idx = diffs[mask].idxmin()
    return True, float(history_values.loc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter to observations published by issue_date
    history = history[history["date"] <= issue_date].copy()

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        last = float(history.loc[history["date"].idxmax(), "admissions"])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: multi-week median ratio
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date, max_days=7
            )

            if not found_target:
                # Fallback: persistence
                prediction = last
            else:
                # Compute ratios for offsets [0, 7, 14, 21]
                ratios = []
                for offset in [0, 7, 14, 21]:
                    week_date = last_date - pd.Timedelta(days=offset)

                    # Find observation at week_date (tight window of 3 days)
                    found_obs, obs_i = find_closest(
                        history["date"], history["admissions"], week_date, max_days=3
                    )
                    if not found_obs:
                        continue

                    # Find prior-year counterpart at week_date - 364d
                    p_week_date = week_date - pd.Timedelta(days=364)
                    found_p, p_obs_i = find_closest(
                        history["date"], history["admissions"], p_week_date, max_days=7
                    )
                    if not found_p or p_obs_i <= 0:
                        continue

                    ratio_i = obs_i / p_obs_i
                    ratios.append(ratio_i)

                if len(ratios) >= 2:
                    median_ratio = float(np.median(ratios))
                    median_ratio = min(10.0, max(0.1, median_ratio))
                    prediction = p_target * median_ratio
                else:
                    # Fall back to parent's single-ratio logic
                    p_last_date = last_date - pd.Timedelta(days=364)
                    found_last, p_last = find_closest(
                        history["date"], history["admissions"], p_last_date, max_days=7
                    )
                    if found_last and p_last > 0:
                        ratio = last / p_last
                        ratio = min(10.0, max(0.1, ratio))
                        prediction = p_target * ratio
                    else:
                        # Fallback: persistence
                        prediction = last
        else:
            # Long-lag branch: plain seasonal naive
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date, max_days=7
            )

            if not found_target:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())
            else:
                prediction = p_target

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```