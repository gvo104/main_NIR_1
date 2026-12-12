```python
"""
Aggregate seasonal ratio with 12-week window for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  1. Find the prior-year target-week value (target_end_date - 364 days, nearest obs within 14 days).
  2. Take up to 12 most recent observations as the "current" window.
  3. For each observation in that window, find its prior-year counterpart (364 days earlier, nearest obs within 14 days).
  4. Collect (current, prior) pairs where prior > 0.
  5. If at least 4 valid pairs: ratio = median(current_values) / median(prior_values), clamped to [0.1, 5.0].
     prediction = prior_year_target_value * ratio.
  6. If fewer than 4 valid pairs: fall back to persistence (last observed value).
- For long-lag origins (>28 days): use nearest prior-year same-week observation (within 7 days); if unavailable, use overall median.
- Fallback for empty history: prediction = 0.

Applicability: Best when the influenza season has a recognizable shape and the current season's
intensity relative to the prior year is a stable ratio. The 12-week median aggregation
reduces variance compared to using individual weekly ratios, providing a more stable
intensity estimate.

Deviation from parent: Instead of computing individual ratios for up to 3 recent weeks and
taking their median, this implementation aggregates the median of current values and the
median of prior values separately over a 12-week window, then computes the ratio from those
two medians. This reduces per-week noise by a factor of roughly sqrt(12) per side.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=14):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: aggregate seasonal ratio with 12-week window
            # Step 1: Find prior-year target
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            target_prior, found_target = find_nearest_obs(
                df, prior_year_target, max_days=14
            )

            if found_target and target_prior is not None:
                # Step 2: Take up to 12 most recent observations
                window_size = min(12, n)
                window = df.iloc[-window_size:]

                # Step 3 & 4: For each obs in window, find prior-year counterpart
                current_values = []
                prior_values = []

                for i in range(window_size):
                    obs_date = window["date"].iloc[i]
                    obs_val = float(window["admissions"].iloc[i])

                    prior_ref = obs_date - pd.Timedelta(days=364)
                    ref_prior, found_ref = find_nearest_obs(df, prior_ref, max_days=14)

                    if found_ref and ref_prior is not None and ref_prior > 0:
                        current_values.append(obs_val)
                        prior_values.append(ref_prior)

                # Step 5: If at least 4 valid pairs, compute aggregate ratio
                if len(current_values) >= 4:
                    med_current = float(np.median(current_values))
                    med_prior = float(np.median(prior_values))
                    ratio = med_current / med_prior
                    ratio = max(0.1, min(5.0, ratio))
                    prediction = target_prior * ratio
                else:
                    # Step 6: Fewer than 4 valid pairs, fall back to persistence
                    prediction = last_value
            else:
                # Prior-year target not found, fall back to persistence
                prediction = last_value
        else:
            # Long lag: use prior-year same-week
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```