"""
Sinusoid-analogue blend for long-lag origins.

Mechanism:
1. Read task.json for target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21: pred = last observed admissions (pure persistence).
5. If gap_days > 21:
   a. Compute sinusoid_pred: fit one-harmonic (n>=52) or two-harmonic (n>=100)
      sinusoid via least squares on dayofyear; evaluate at target dayofyear.
      If n < 52, use closest-to-target-365 value as sinusoid_pred.
   b. Compute analogue: find observation closest to (target_end_date - 365 days)
      within ±21 days.
   c. If analogue found: pred = 0.5 * analogue_value + 0.5 * sinusoid_pred.
   d. If no analogue within ±21 days: pred = sinusoid_pred.
6. Clip to max(0, pred). Write prediction.json.

Rationale: The single seasonal analogue is a noisy point estimate; blending it
50/50 with the parametric one-harmonic sinusoid (which smooths over the full
seasonal cycle) reduces forecast variance on the 7 long-lag origins (gap
161-203 days). The sinusoid fitted over all available history provides a
smoothed seasonal shape less sensitive to one week's noise.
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
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 21:
            # Pure persistence: use the single most recent observation
            pred = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: blend sinusoid with seasonal analogue
            sinusoid_pred = compute_sinusoid_pred(
                df["date"], df["admissions"], target_end_date
            )

            # Find seasonal analogue closest to target_end_date - 365 days
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                analogue_value = float(df["admissions"].values[idx])
                pred = 0.5 * analogue_value + 0.5 * sinusoid_pred
            else:
                # No seasonal match within ±21 days; use sinusoid alone
                pred = sinusoid_pred

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
