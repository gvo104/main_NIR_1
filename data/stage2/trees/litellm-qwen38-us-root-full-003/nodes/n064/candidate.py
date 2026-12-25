#!/usr/bin/env python3
"""
Short-lag trend-corrected seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28):
  (a) Seasonal ratio: prediction_base = last_obs_admissions * (obs_a / obs_b)
      where obs_a = closest observation to (target_end_date - 364d),
            obs_b = closest observation to (last_obs_date - 364d).
      If obs_b == 0, prediction_base = last_obs_admissions.
  (b) Trend correction: OLS slope on the last min(6, n) rows (week-index 0..k-1),
      trend_correction = slope * gap_weeks * 0.5.
      If n < 3 or slope non-finite, trend_correction = 0.
  (c) prediction = prediction_base + trend_correction.

- Long-lag regime (gap_days > 28): Annual analogue with damped YoY scale
  (unchanged from parent). base = closest obs to (target_end_date - 364d) within 28d.
  scale = 1 + 0.25 * (last_obs / prior_obs - 1), clamped to [0.80, 1.25].
  prediction = base * scale.

Applicability: The trend correction addresses the case where the current season
is accelerating or decelerating relative to last year's trajectory. The 0.5 damping
factor prevents over-correction. The long-lag branch handles origins where the
last observation is far from the target date.

Deviation from parent: Added OLS trend correction in the short-lag branch to
account for trajectory divergence between the current and prior season.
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
            # Short-lag: seasonal ratio + trend correction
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
                seasonal_pred = last_obs_admissions * (
                    obs_a_admissions / obs_b_admissions
                )
            else:
                seasonal_pred = last_obs_admissions

            # Trend correction: OLS slope on last min(6, n) rows
            k = min(6, n)
            trend_correction = 0.0
            if n >= 3:
                recent_admissions = history["admissions"].iloc[-k:].values.astype(float)
                x = np.arange(k, dtype=float)
                # OLS slope = cov(x,y) / var(x)
                x_mean = x.mean()
                y_mean = recent_admissions.mean()
                sxx = np.sum((x - x_mean) ** 2)
                if sxx > 0:
                    sxy = np.sum((x - x_mean) * (recent_admissions - y_mean))
                    slope = sxy / sxx
                    if np.isfinite(slope):
                        gap_weeks = gap_days / 7.0
                        trend_correction = slope * gap_weeks * 0.5

            prediction = seasonal_pred + trend_correction

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
