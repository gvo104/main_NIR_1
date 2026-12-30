

```python
"""
Multi-week ratio smoothing for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute target_lag = (target_end_date - last_obs_date).days.
3. Find A = closest history value to (target_end_date - 365) within 42 days.
4. If target_lag <= 56 (short-lag path):
   a. k = max(2, min(4, n-1)) weeks to use.
   b. For each of the last k weeks (dates d_i), find its 365-day-prior analogue a_i within 42 days.
   c. Collect valid pairs where a_i is not None and a_i > 0.
   d. If at least 2 valid pairs: ratio = mean(valid_current) / mean(valid_prior), clamped to [0.2, 5.0].
   e. If fewer than 2 valid pairs: fall back to single-week ratio (last_obs_value / B).
   f. prediction = A * ratio.
5. If target_lag > 56: season-peak ratio scaling (unchanged from parent).
6. Clamp to max(0, prediction); ensure finite.

Rationale: The parent's short-lag path uses a single-week ratio (last_obs / its analogue),
which is noisy when the last observation is at an unusual point in the seasonal curve.
Averaging the ratio over the last 3-4 weeks (each compared to its own 365-day-prior analogue)
reduces variance in the ratio estimate, especially on the 28 short-lag origins where the
single-week ratio is dominated by one data point.

Control check (sample n064):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34), target_lag = 14 <= 56
- k = 4, last 4 weeks: 2024-10-19(5), 2024-10-26(12), 2024-11-02(27), 2024-11-09(34)
- A: analogue of 2024-11-23 is 2023-11-23, closest is 2023-11-25 (102)
- Analogues for the 4 weeks found in history (e.g., 2023-11-11=54 for 2023-11-09)
- mean_current = (5+12+27+34)/4 = 19.5, mean_prior = mean of their analogues
- ratio = 19.5 / mean_prior, clamped to [0.2, 5.0]
- prediction = 102 * ratio (differs from single-week prediction of ~64.2)
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 3: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Fallback: no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 2: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Short-lag: multi-week ratio smoothing
            k = max(2, min(4, n - 1))

            # Get the last k weeks
            last_k = df.iloc[-k:]

            # For each of the last k weeks, find its 365-day-prior analogue
            valid_current = []
            valid_prior = []

            for i in range(len(last_k)):
                d_i = last_k["date"].iloc[i]
                v_i = float(last_k["admissions"].iloc[i])
                analogue_date_i = d_i - pd.Timedelta(days=365)
                a_i, _ = find_closest_analogue(df, analogue_date_i, max_days=42)
                if a_i is not None and a_i > 0:
                    valid_current.append(v_i)
                    valid_prior.append(a_i)

            if len(valid_current) >= 2:
                mean_current = float(np.mean(valid_current))
                mean_prior = float(np.mean(valid_prior))
                if mean_prior > 0:
                    ratio = mean_current / mean_prior
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
            else:
                # Fallback: single-week ratio (parent's logic)
                last_analogue_date = last_obs_date - pd.Timedelta(days=365)
                B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)
                if B is not None and B > 0:
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.2, 5.0))
                    prediction = A * ratio
                else:
                    prediction = A
        else:
            # Long-lag: season-peak ratio scaling (same as parent)
            window_start = last_obs_date - pd.Timedelta(weeks=26)
            window_end = last_obs_date

            current_window = df[
                (df["date"] >= window_start) & (df["date"] <= window_end)
            ]
            if len(current_window) > 0:
                current_peak = float(current_window["admissions"].max())
            else:
                current_peak = last_obs_value

            prior_window_start = window_start - pd.Timedelta(days=365)
            prior_window_end = window_end - pd.Timedelta(days=365)

            prior_window = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]
            if len(prior_window) > 0:
                prior_peak = float(prior_window["admissions"].max())
            else:
                prior_peak = 0.0

            if prior_peak > 0:
                season_ratio = current_peak / prior_peak
                season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                prediction = A * season_ratio
            else:
                prediction = A

    # Clamp and ensure finite
    prediction = float(prediction)
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```