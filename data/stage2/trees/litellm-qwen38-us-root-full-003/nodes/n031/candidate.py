#!/usr/bin/env python3
"""
Long-lag damped year-over-year season scale for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Seasonal ratio adjustment (preserved from parent).
  prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  where obs_a = closest to (target_end_date - 364 days),
        obs_b = closest to (last_obs_date - 364 days).
  If obs_b_admissions == 0, fallback to last_obs_admissions.

- Long-lag regime (gap_days > 28): Annual analogue with damped YoY scale.
  base = observation closest to (target_end_date - 364 days), if within 28 days.
  scale = damped year-over-year ratio from last observation to its one-year-ago counterpart.
  raw = current / prior, where current = last_obs_admissions,
        prior = observation closest to (last_obs_date - 364 days), if within 28 days.
  scale = 1 + 0.25 * (raw - 1), clamped to [0.80, 1.25].
  prediction = base * scale.
  If base not found (no row within 28 days), prediction = 0.0.
  If prior not valid, prior_admissions == 0, or current/prior nonfinite, scale = 1.0.

Applicability: The damped YoY scale captures level changes between seasons
(e.g., a season that is trending higher or lower than the prior year) without
overreacting to a single noisy week. The 0.25 damping factor and [0.80, 1.25]
clamp prevent extreme adjustments.

Deviation from parent: The long-lag branch now applies a damped YoY scale to
the annual analogue instead of using it raw. This should improve the 7 long-lag
origins when seasonal level is trending.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue with damped YoY scale
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                base = float(history["admissions"].iloc[idx])

                # Compute damped YoY scale
                prior_date = last_obs_date - pd.Timedelta(days=364)
                diffs_prior = (history["date"] - prior_date).abs()
                idx_prior = diffs_prior.idxmin()
                min_diff_prior = diffs_prior.iloc[idx_prior]

                if (
                    min_diff_prior <= pd.Timedelta(days=28)
                    and float(history["admissions"].iloc[idx_prior]) > 0
                ):
                    prior_admissions = float(history["admissions"].iloc[idx_prior])
                    raw = last_obs_admissions / prior_admissions
                    if np.isfinite(raw):
                        scale = 1.0 + 0.25 * (raw - 1.0)
                        scale = float(np.clip(scale, 0.80, 1.25))
                    else:
                        scale = 1.0
                else:
                    scale = 1.0

                prediction = base * scale
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment (preserved from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
