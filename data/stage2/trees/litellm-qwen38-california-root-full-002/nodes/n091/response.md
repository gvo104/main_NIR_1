

```python
#!/usr/bin/env python3
"""
Trajectory-corrected multi-week ratio for weekly California influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3):
  1. Compute k = min(4, n). For each of the last k observations at date d_i with value v_i,
     find the observation closest to (d_i - 364 days) within 14 days. If found with value p_i > 0,
     record ratio r_i = v_i / p_i. Collect valid_ratios (in chronological order).
  2. Compute A = closest observation to (target_end_date - 364) within 14 days.
     Compute B = closest observation to (last_date - 364) within 14 days.
  3. If len(valid_ratios) >= 2 and A is not None and B is not None and B > 0:
     - r_last = the ratio for the most recent observation that has a valid ratio
       (since ratios are collected in chronological order, this is valid_ratios[-1]).
     - If r_last > 0: correction = clip(mean(valid_ratios) / r_last, 0.5, 2.0)
       forecast = last_obs * (A/B) * correction
     - Else: forecast = last_obs * (A/B)
  4. If conditions in step 3 not met: fall back to persistence (forecast = last_obs).

- Long-gap case (gap_days > 28 or n < 3): 50/50 blend of the annual-analogue observation
  (closest to target_end_date - 364 days within 14 days) with the mean of all same-calendar-month
  observations across all available years.

Key insight over the parent: The parent computed forecast = last_obs * mean(valid_ratios), which
mixes the seasonal trajectory and the severity shift into a single number. This implementation
separates them: (A/B) captures the trajectory from the last observation's position to the
target's position in the prior-year season, while (mean_ratios / r_last) is a bounded severity
correction that retains the multi-week averaging benefit. This allows each signal to contribute
its appropriate component.

Forecast is clipped to nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, window_days=14):
    """Find the observation in df closest to target_date within window_days.
    Returns the admissions value or None if no observation is within the window."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=window_days):
        return float(df["admissions"].iloc[idx])
    return None


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Trajectory-corrected multi-week ratio approach
        k = min(4, n)
        recent = df.iloc[-k:].reset_index(drop=True)

        valid_ratios = []

        for i in range(len(recent)):
            d_i = recent["date"].iloc[i]
            v_i = float(recent["admissions"].iloc[i])
            target_prior = d_i - pd.Timedelta(days=364)

            p_val = find_closest_obs(df, target_prior, window_days=14)

            if p_val is not None and p_val > 0:
                valid_ratios.append(v_i / p_val)

        # Compute A (prior-year counterpart of target) and B (prior-year counterpart of last obs)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        A = find_closest_obs(df, target_minus_364, window_days=14)

        last_obs_minus_364 = last_date - pd.Timedelta(days=364)
        B = find_closest_obs(df, last_obs_minus_364, window_days=14)

        if len(valid_ratios) >= 2 and A is not None and B is not None and B > 0:
            # r_last: ratio for the most recent observation that has a valid ratio.
            # Since recent is sorted chronologically and we iterate in order,
            # valid_ratios[-1] corresponds to the most recent valid ratio.
            r_last = valid_ratios[-1]

            if r_last > 0:
                mean_ratio = float(np.mean(valid_ratios))
                correction = float(np.clip(mean_ratio / r_last, 0.5, 2.0))
                forecast = last_obs * (A / B) * correction
            else:
                forecast = last_obs * (A / B)
        else:
            # Fallback to persistence
            forecast = last_obs
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        analogue = find_closest_obs(df, target_minus_364, window_days=14)

        if analogue is None:
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            seasonal_mean = analogue

        forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```