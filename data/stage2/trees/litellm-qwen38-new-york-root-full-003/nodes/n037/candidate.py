#!/usr/bin/env python3
"""
Ratio-adaptive blend weight for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21: Use ratio-adaptive blend weight.
  (1) Find seasonal_analogue (closest row to target_end_date - 364d within 21 days).
      If not found or is 0, forecast = last_obs.
  (2) Compute ratio = last_obs / seasonal_analogue.
  (3) Determine weight_recent:
      - ratio < 0.5 → weight_recent = 0.4 (epidemic likely shifted later, trust seasonal more)
      - ratio > 2.0 → weight_recent = 0.6 (current level much higher, trust recent more)
      - else        → weight_recent = 0.5 (balanced)
  (4) forecast = weight_recent * last_obs + (1 - weight_recent) * seasonal_analogue.
- If gap_days > 21: retain parent logic unchanged (medium/long branches and off-season reset).

Rationale: When last_obs is much lower than the seasonal analogue (ratio < 0.5), the epidemic
is likely shifted later in the season and the seasonal analogue is a better predictor of the
target than the current low level. Shifting blend weight toward the seasonal in this regime
should reduce underprediction on short-lag origins during early-season catch-up phases.

Control check: gap=14 <= 21 triggers ratio-adaptive branch.
  last_obs = 55 (2024-11-09), seasonal_analogue = 178 (2023-11-25)
  ratio = 55/178 ≈ 0.31 < 0.5, weight_recent = 0.4
  forecast = 0.4*55 + 0.6*178 = 22 + 106.8 = 128.8
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 21:
        # Ratio-adaptive blend weight (new direction)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue = None

        if seasonal_analogue is None or seasonal_analogue == 0:
            forecast = last_obs
        else:
            ratio = last_obs / seasonal_analogue
            if ratio < 0.5:
                weight_recent = 0.4
            elif ratio > 2.0:
                weight_recent = 0.6
            else:
                weight_recent = 0.5
            forecast = (
                weight_recent * last_obs + (1.0 - weight_recent) * seasonal_analogue
            )

    elif gap_days <= 60:
        # Parent medium branch unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean

    elif gap_days <= 120:
        # Parent long branch unchanged
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
        else:
            forecast = float(df["admissions"].iloc[idx])

    else:
        # gap_days > 120: off-season reset (parent logic unchanged)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        if target_value is not None:
            if base_value is not None:
                forecast = 0.85 * float(target_value) + 0.15 * float(base_value)
            else:
                forecast = 0.95 * float(target_value) + 0.05 * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        else:
            forecast = 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
