

```python
"""
Smoothed multi-week prior-year ratio for Texas influenza hospital admissions.

Mechanism: Instead of using a single nearest point for the prior-year seasonal
ratio, this implementation averages all prior-year observations within a ±14-day
window around the target prior date and the d0 prior date. This reduces single-
point noise in the seasonal ratio r = T/L, yielding a more stable prediction.

Steps:
1. Read task.json and history.csv.
2. Compute target_prior = target_end_date - 1 year and d0_prior = d0 - 1 year.
3. For T: select all rows with date in [target_prior - 14d, target_prior + 14d].
   If count >= 1, set T = mean of their admissions. If count == 0, expand to
   ±21d, then ±28d; if still empty, fall back to find_nearest_row with windows
   (7, 14, 21).
4. For L: same procedure around d0_prior.
5. If L > 0 and T is finite: r = clip(T/L, 0.25, 4); prediction = max(0, v0 * r).
6. Fallbacks: if T missing, predict v0. If L missing or zero, predict T if
   available else v0. If no history, predict 0.

Rationale: In the short_lag case, both 2023-11-25 (534) and 2023-11-11 (427)
fall within 14 days of target_prior 2023-11-23. Averaging gives T=480.5 instead
of the parent's 534, producing a more conservative ratio of ~1.125 vs ~1.25.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21)):
    """Find the nearest row to target_date, expanding window if needed.
    Ties broken by later date. Returns the row (as a Series) or None."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            distances = (candidates["date"] - target_date).abs()
            min_dist = distances.min()
            tied = candidates[distances == min_dist]
            # tied is already sorted by date (df is sorted), so last is later
            return tied.iloc[-1]
    return None


def find_window_mean(df, target_date, windows=(14, 21, 28)):
    """Find the mean of all rows within expanding windows around target_date.
    Returns the mean value or None if no rows found in any window."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            return float(candidates["admissions"].mean())
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Find latest non-missing row (d0, v0)
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    # Compute T: mean of all rows within ±14d of (target_end_date - 1 year)
    target_prior = target_end_date - pd.DateOffset(years=1)
    T = find_window_mean(df, target_prior, windows=(14, 21, 28))

    # If window mean found nothing, fall back to nearest row
    if T is None:
        t_row = find_nearest_row(df, target_prior, windows=(7, 14, 21))
        if t_row is not None and pd.notna(t_row["admissions"]):
            T = float(t_row["admissions"])

    if d0 is None:
        # d0 is missing: predict T if finite else 0
        if T is not None and np.isfinite(T):
            prediction = max(0.0, T)
        else:
            prediction = 0.0
    else:
        # Compute L: mean of all rows within ±14d of (d0 - 1 year)
        d0_prior = d0 - pd.DateOffset(years=1)
        L = find_window_mean(df, d0_prior, windows=(14, 21, 28))

        # If window mean found nothing, fall back to nearest row
        if L is None:
            l_row = find_nearest_row(df, d0_prior, windows=(7, 14, 21))
            if l_row is not None and pd.notna(l_row["admissions"]):
                L = float(l_row["admissions"])

        if (
            v0 is not None
            and np.isfinite(v0)
            and T is not None
            and np.isfinite(T)
            and L is not None
            and np.isfinite(L)
            and L > 0
        ):
            r = T / L
            r = max(0.25, min(4.0, r))
            prediction = max(0.0, v0 * r)
        else:
            # Fallback: predict T if finite, else v0 if finite, else 0
            if T is not None and np.isfinite(T):
                prediction = max(0.0, T)
            elif v0 is not None and np.isfinite(v0):
                prediction = max(0.0, v0)
            else:
                prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```