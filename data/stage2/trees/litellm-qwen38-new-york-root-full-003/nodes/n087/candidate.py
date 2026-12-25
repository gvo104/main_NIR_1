"""
Sinusoid-analogue ensemble for long-lag weekly NY influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. If lag_days <= 28 (short-lag branch):
   - Seasonal-ratio persistence (unchanged from parent)
3. If lag_days > 28 (long-lag branch - MODIFIED per direction n042-d001):
   - Compute nearest prior-year analogue: find history date closest to
     (target_end_date - 365 days) within 21 days -> 'analogue'
   - Fit a parametric sinusoid on all available history using np.linalg.lstsq:
     * n >= 52: intercept + sin/cos at 2*pi and 4*pi over 365.25 days
     * 26 <= n < 52: intercept + sin/cos at 2*pi over 365.25 days
     * n < 26: nearest prior-year observation
   - Evaluate at target_end_date's day-of-year -> 'sinusoid_pred'
   - If analogue exists (within 21 days): pred = 0.5 * analogue + 0.5 * sinusoid_pred
   - If no analogue within 21 days: pred = sinusoid_pred
4. Clip to max(0, pred)

Rationale: The parent's long-lag branch uses a single prior-year value, which
can be an outlier. Blending 50/50 with a smoothed seasonal sinusoid hedges
between a potentially anomalous year and the overall seasonal shape, reducing
variance on the 7 long-lag origins where the target falls in peak flu season
but the last observation is in late spring.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_date(dates, target_date, max_days=28):
    """Find the index of the nearest date to target_date within max_days.
    Ties choose the earlier date. Returns None if no date within max_days."""
    diffs = (dates - target_date).dt.days.values
    abs_days = np.abs(diffs)
    min_abs = np.min(abs_days)
    if min_abs > max_days:
        return None
    mask = abs_days == min_abs
    candidates = np.where(mask)[0]
    return int(candidates[0])


def fit_sinusoid(dates, y, target_end_date, n):
    """Fit a parametric sinusoid and predict at target_end_date's day-of-year."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 52:
        # Two harmonics: intercept + sin/cos at fundamental + sin/cos at 2nd harmonic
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
    elif n >= 26:
        # One harmonic: intercept + sin/cos at fundamental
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
        # Very short history: use nearest prior-year value
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal-ratio persistence
            target_prev = target_end_date - pd.Timedelta(days=364)
            last_prev = last_obs_date - pd.Timedelta(days=364)

            idx_target = find_nearest_date(df["date"], target_prev, max_days=28)
            idx_base = find_nearest_date(df["date"], last_prev, max_days=28)

            if idx_target is not None and idx_base is not None:
                target_y = float(df["admissions"].iloc[idx_target])
                base_y = float(df["admissions"].iloc[idx_base])
                if base_y > 0:
                    ratio = target_y / base_y
                    ratio = min(max(ratio, 0.25), 4.0)
                    pred = last_y * ratio
                else:
                    pred = last_y
            else:
                pred = last_y
        else:
            # Long-lag: sinusoid-analogue ensemble
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            y = df["admissions"].values.astype(float)
            sinusoid_pred = fit_sinusoid(df["date"], y, target_end_date, n)

            if min_abs_days <= 21:
                analogue = float(df["admissions"].values[idx])
                pred = 0.5 * analogue + 0.5 * sinusoid_pred
            else:
                pred = sinusoid_pred

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
