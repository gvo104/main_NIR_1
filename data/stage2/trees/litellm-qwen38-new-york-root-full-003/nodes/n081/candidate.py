"""
Seasonal-ratio adjusted persistence for short-lag, with seasonal-analogue/sinusoid for long-lag.

Mechanism:
1. Read task.json for target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days > 21 (long-lag branch):
   a. Find closest observation to (target_end_date - 365 days) within ±21 days.
   b. If found: pred = that observation's value (pure seasonal analogue).
   c. If not found: pred = sinusoid prediction (one-harmonic for n>=52, two-harmonic for n>=100,
      closest-to-target-365 for n<52).
5. If gap_days <= 21 (short-lag branch):
   a. last_obs_value = most recent observation.
   b. Find obs_a: closest observation to (last_obs_date - 365 days) within ±14 days.
   c. Find obs_b: closest observation to (target_end_date - 365 days) within ±14 days.
   d. If both found and obs_a_value > 0: ratio = obs_b_value / obs_a_value;
      pred = last_obs_value * ratio.
   e. If either not found or obs_a_value == 0: pred = last_obs_value (persistence fallback).
6. Clip to max(0, pred). Write prediction.json.

Rationale: In the short-lag case, the season is often ramping up or down. Pure persistence
assumes flat levels over the gap, ignoring intra-seasonal trends. By scaling the last
observation by the ratio of last year's target-week value to last year's value at the
corresponding relative position (same offset from last observation), we project the current
level forward using last year's intra-season shape. This captures seasonal acceleration
or deceleration that persistence misses.

Deviation from parent: The short-lag branch is replaced from pure persistence to
seasonal-ratio adjusted persistence. The long-lag branch uses the pure seasonal analogue
when available (rather than the parent's 50/50 blend with sinusoid), falling back to
sinusoid only when no analogue is within ±21 days.
"""

import json
import os
import numpy as np
import pandas as pd


def compute_sinusoid_pred(dates, admissions, target_end_date):
    """Fit a parametric sinusoid model and evaluate at target dayofyear."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        # Two-harmonic sinusoid
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        # One-harmonic sinusoid
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        # Fallback for n < 52: use closest-to-target-365 value
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def find_closest_obs(dates, values, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns (value, found) tuple."""
    diffs = np.abs((dates - target_date).dt.days.values)
    idx = int(np.argmin(diffs))
    if diffs[idx] <= max_days:
        return float(values.values[idx]), True
    return None, False


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n < 1:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 21:
            # Long-lag branch: pure seasonal analogue, fallback to sinusoid
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                pred = compute_sinusoid_pred(
                    df["date"], df["admissions"], target_end_date
                )
        else:
            # Short-lag branch: seasonal-ratio adjusted persistence
            # Find obs_a: closest to (last_obs_date - 365 days) within ±14 days
            last_year_last_obs = last_obs_date - pd.Timedelta(days=365)
            obs_a_val, found_a = find_closest_obs(
                df["date"], df["admissions"], last_year_last_obs, max_days=14
            )

            # Find obs_b: closest to (target_end_date - 365 days) within ±14 days
            last_year_target = target_end_date - pd.Timedelta(days=365)
            obs_b_val, found_b = find_closest_obs(
                df["date"], df["admissions"], last_year_target, max_days=14
            )

            if found_a and found_b and obs_a_val > 0:
                ratio = obs_b_val / obs_a_val
                pred = last_obs_value * ratio
            else:
                # Fallback: pure persistence
                pred = last_obs_value

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
