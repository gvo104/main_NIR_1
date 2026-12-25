"""
Multi-year autumn ensemble for weekly NY influenza hospital admissions.

Mechanism:
1. Parse task.json for target_end_date; read history.csv sorted by date.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28: prediction = last observed admissions (persistence).
4. If lag_days > 28: multi-year autumn ensemble:
   a. For k = 1, 2, 3: compute target_k = target_end_date - k*364 days.
   b. For each target_k, find the nearest date in history within ±21 days.
   c. Collect all found values into analogue_values.
   d. If len(analogue_values) >= 1: prediction = mean(analogue_values).
   e. If no analogue found at all: fall back to sinusoid (two-harmonic if n>=100,
      one-harmonic if n>=52, nearest same-week-last-year otherwise).
5. Clip prediction to max(0, pred).

Rationale: For long-lag origins (161-203 day gaps), the history spans ~1.5 years,
so at least one (often two) prior autumn values exist. The mean of multiple
analogues is more stable than any single one, and avoids the noisy spring-ratio
scaling that inflated the parent's MAE by ~12 points over n020.

Deviation from parent: The parent used a single prior-year analogue with a shrunk
spring scale factor (last_y / prior_y). This version replaces that with a
multi-year ensemble average across k=1,2,3 prior years, removing the noisy
ratio scaling entirely. This reduces variance from the single-analogue approach
and eliminates the source of the parent's excess error.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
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
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def find_nearest_date(dates, target_date, max_days):
    """Find the index of the date in `dates` closest to `target_date` within `max_days`.
    Ties choose the earlier date. Returns index or None if not found."""
    diffs = (dates - target_date).dt.days.values
    abs_diffs = np.abs(diffs)
    min_abs = float(np.min(abs_diffs))
    if min_abs > max_days:
        return None
    candidates = np.where(abs_diffs == min_abs)[0]
    if len(candidates) > 1:
        candidate_dates = dates.iloc[candidates]
        earliest_pos = int(np.argmin(candidate_dates.values))
        return int(candidates[earliest_pos])
    return int(candidates[0])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        # Compute lag: days from last observation to target_end_date
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: use persistence (last observed value)
            pred = last_y
        else:
            # Long-lag: multi-year autumn ensemble
            analogue_values = []
            for k in range(1, 4):
                target_k = target_end_date - pd.Timedelta(days=k * 364)
                idx = find_nearest_date(df["date"], target_k, 21)
                if idx is not None:
                    analogue_values.append(float(df["admissions"].iloc[idx]))

            if len(analogue_values) >= 1:
                pred = float(np.mean(analogue_values))
            else:
                # No analogue found at all: fall back to sinusoid
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
