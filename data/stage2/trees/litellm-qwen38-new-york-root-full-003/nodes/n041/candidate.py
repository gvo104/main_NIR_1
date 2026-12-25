"""
Seasonal ratio scaling for long-lag origins, with damped trend for short-lag.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 21:
   - Damped linear trend on last min(4, n) observations with damping factor 0.6.
   - Fallback to persistence if n < 3.
4. If gap_days > 21:
   a. Find seasonal_analogue: observation closest to (target_end_date - 365 days)
      within ±21 days. If none within tolerance, use sinusoid fallback.
   b. Compute ratio: take last min(4, n) observations (current season tail).
      For each, find the observation in history closest to (that date - 365 days).
      ratio = mean(current_k) / max(mean(last_year_k), 1.0).
   c. If ratio is finite and 0.1 <= ratio <= 10: prediction = seasonal_analogue * ratio.
      Else: prediction = seasonal_analogue.
5. Clip to max(0, pred).

Deviation: For the last-year matching in step 4b, each matched observation must
be within 28 days of the target date; otherwise the ratio is rejected and the
un-scaled seasonal_analogue is used. This prevents spurious matches when the
history has large seasonal gaps.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, admissions, target_end_date):
    """Sinusoid model as ultimate fallback when no seasonal analogue exists."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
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
            if n < 3:
                pred = float(df["admissions"].iloc[-1])
            else:
                k = min(4, n)
                recent = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

                x_mean = x.mean()
                y_mean = recent.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (recent - y_mean))

                if Sxx == 0:
                    b = 0.0
                else:
                    b = Sxy / Sxx

                pred = float(recent[-1] + 0.6 * b)
        else:
            # Long-lag: seasonal analogue with ratio scaling
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                seasonal_analogue = float(df["admissions"].values[idx])
            else:
                seasonal_analogue = sinusoid_fallback(
                    df["date"], df["admissions"], target_end_date
                )

            # Compute year-over-year ratio for scaling
            k = min(4, n)
            recent_dates = df["date"].values[-k:]
            recent_vals = df["admissions"].values[-k:].astype(float)

            last_year_vals = []
            ratio_valid = True

            for d in recent_dates:
                target_ly = pd.Timestamp(d) - pd.Timedelta(days=365)
                diffs_ly = np.abs((df["date"] - target_ly).dt.days.values)
                idx_ly = int(np.argmin(diffs_ly))
                if diffs_ly[idx_ly] <= 28:
                    last_year_vals.append(float(df["admissions"].values[idx_ly]))
                else:
                    ratio_valid = False
                    break

            if ratio_valid and len(last_year_vals) == k:
                mean_current = float(np.mean(recent_vals))
                mean_last_year = float(np.mean(last_year_vals))
                ratio = mean_current / max(mean_last_year, 1.0)

                if np.isfinite(ratio) and 0.1 <= ratio <= 10.0:
                    pred = seasonal_analogue * ratio
                else:
                    pred = seasonal_analogue
            else:
                pred = seasonal_analogue

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
