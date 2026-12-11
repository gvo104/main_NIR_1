"""
Seasonal ratio scaling for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Compute a seasonal intensity ratio by comparing recent observations to their
  prior-year counterparts (364 days earlier). The ratio scales the prior-year
  target-week value to produce the forecast. Multiple recent reference points
  are used (up to 3) and the median ratio is taken for robustness. The ratio
  is clamped to [0.2, 5.0] to prevent extreme predictions from noisy references.
- For long-lag origins (>28 days): use the nearest prior-year same-week
  observation (within 7 days); if unavailable, use the overall median.
- Fallback to persistence (last observed value) when the ratio mechanism
  cannot be applied (missing references, zero denominators).

Applicability: Best when the influenza season has a recognizable shape
(rising, peak, or declining) and the current season's intensity relative to
the prior year is a stable ratio. This captures seasonal trajectory that
pure persistence ignores.

Deviation from instructions: Uses median of up to 3 recent reference ratios
instead of a single ratio for robustness against noisy individual observations.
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
            # Seasonal ratio scaling
            # Find prior-year target
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            target_prior, found_target = find_nearest_obs(
                df, prior_year_target, max_days=14
            )

            if found_target and target_prior is not None:
                # Compute ratios from up to 3 most recent observations
                ratios = []
                for i in range(min(3, n)):
                    obs_date = df["date"].iloc[-1 - i]
                    obs_val = float(df["admissions"].iloc[-1 - i])

                    prior_ref = obs_date - pd.Timedelta(days=364)
                    ref_prior, found_ref = find_nearest_obs(df, prior_ref, max_days=14)

                    if found_ref and ref_prior is not None and ref_prior > 0:
                        ratios.append(obs_val / ref_prior)

                if ratios:
                    ratio = float(np.median(ratios))
                    # Clamp ratio to prevent extreme predictions
                    ratio = max(0.2, min(5.0, ratio))
                    prediction = target_prior * ratio
                else:
                    # No valid ratios, fall back to persistence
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
