

```python
"""
Two-week mean for short-lag, spring-scaled prior-year analogue for long-lag.

Mechanism:
1. Parse task.json for target_end_date; read history.csv sorted by date.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28: short-lag branch:
   a. If n >= 2: prediction = (admissions[-1] + admissions[-2]) / 2.0
   b. If n == 1: prediction = admissions[-1] (fallback to persistence).
4. If lag_days > 28: long-lag branch (spring-scaled prior-year analogue):
   a. Find base: nearest history date to (target_end_date - 364 days) within 21 days.
   b. If base found, find prior_y: nearest history date to (last_date - 364 days) within 28 days.
   c. If prior_y > 0: compute shrunk interannual spring scale
      raw = last_y / prior_y; r = 1 + 0.5*(raw - 1); r clipped to [0.5, 2.0]
      pred = base * r
   d. If prior_y missing or zero: pred = base (unscaled)
   e. If no base: fall back to sinusoid (two-harmonic if n>=100, one-harmonic if n>=52,
      nearest same-week-last-year otherwise).
5. Clip prediction to max(0, pred).
6. Fallback: if n==0, prediction = 0.0.
7. Write {"prediction": pred} to ./working/prediction.json.

Rationale: For short-lag origins (14-day gap), flu admissions have substantial week-to-week
stochastic noise. Using the mean of the last two observations instead of pure persistence
reduces the impact of a single-week spike or dip, providing a more robust level estimate
that should reduce MAE on average.

Deviation from parent: Only the short-lag branch is modified. The parent used pure
persistence (last observed value). This version uses the arithmetic mean of the last
two observations to smooth out single-week noise.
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
        # For very short histories, use nearest observation to same week last year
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
    # Find all indices with minimum absolute difference
    candidates = np.where(abs_diffs == min_abs)[0]
    if len(candidates) > 1:
        # Choose the earlier date among ties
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
            # Short-lag: use two-week mean for robustness
            if n >= 2:
                second_last_y = float(df["admissions"].iloc[-2])
                pred = (last_y + second_last_y) / 2.0
            else:
                # Fallback to persistence if only one observation
                pred = last_y
        else:
            # Long-lag: spring-scaled prior-year analogue
            # Step a: Find base (nearest to target_end_date - 364 days within 21 days)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            base_idx = find_nearest_date(df["date"], target_last_year, 21)

            if base_idx is not None:
                base = float(df["admissions"].iloc[base_idx])

                # Step b: Find prior_y (nearest to last_date - 364 days within 28 days)
                prior_date = last_obs_date - pd.Timedelta(days=364)
                prior_idx = find_nearest_date(df["date"], prior_date, 28)

                if prior_idx is not None:
                    prior_y = float(df["admissions"].iloc[prior_idx])
                    if prior_y > 0:
                        # Step c: Compute shrunk interannual spring scale
                        raw = last_y / prior_y
                        r = 1.0 + 0.5 * (raw - 1.0)
                        r = min(max(r, 0.5), 2.0)
                        pred = base * r
                    else:
                        # prior_y is zero: unscaled base
                        pred = base
                else:
                    # No prior_y found: unscaled base
                    pred = base
            else:
                # No base found: fall back to sinusoid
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
```