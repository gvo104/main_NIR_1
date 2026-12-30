

```python
"""
Two-year seasonal ratio blend for Texas influenza hospital admissions.

Mechanism: Computes both a 1-year and a 2-year seasonal ratio. The 1-year ratio
r1 = T1/L1 uses the nearest observations to (target_end_date - 1y) and (d0 - 1y).
The 2-year ratio r2 = T2/L2 uses the nearest observations to (target_end_date - 2y)
and (d0 - 2y). When both ratios are available, they are averaged (0.5*r1 + 0.5*r2)
to reduce variance from single-year anomalies. When only one is available, that
ratio is used. The final prediction is max(0, v0 * r).

This provides robustness against single-year anomalies (e.g., unusually early or
late flu seasons) by blending two independent seasonal estimates.

Steps:
1. Read task.json and history.csv. Filter to date <= issue_date. Sort by date.
2. Find d0, v0 (latest non-missing row).
3. Compute 1-year ratio with expanding windows (7,14,21,28,35).
4. Compute 2-year ratio with same windows.
5. Blend: if both available, r = 0.5*r1 + 0.5*r2; else use whichever is available.
6. prediction = max(0, v0 * r).
7. Fallbacks: if no ratio but T1 finite, predict T1. If T1 missing, predict v0.
   If no history, predict 0.
8. Ensure output is finite and nonnegative.

Deviation from parent: The parent uses window means (averaging all rows within
±14d) for T and L. This implementation follows the direction's instruction to use
nearest single rows with expanding windows (7,14,21,28,35), which is simpler and
aligns with the direction's check expectations.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21, 28, 35)):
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


def compute_ratio(df, target_prior, d0_prior, windows=(7, 14, 21, 28, 35)):
    """Compute the seasonal ratio T/L for a given pair of prior dates.
    Returns (T, L, ratio) where ratio is clipped to [0.25, 4] or None if
    L is missing/zero."""
    t_row = find_nearest_row(df, target_prior, windows=windows)
    T = None
    if t_row is not None and pd.notna(t_row["admissions"]):
        T = float(t_row["admissions"])

    l_row = find_nearest_row(df, d0_prior, windows=windows)
    L = None
    if l_row is not None and pd.notna(l_row["admissions"]):
        L = float(l_row["admissions"])

    if T is not None and L is not None and L > 0:
        r = T / L
        r = max(0.25, min(4.0, r))
        return T, L, r
    return T, L, None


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

    if d0 is None:
        # No valid observation found
        prediction = 0.0
    else:
        # Compute 1-year ratio
        target_prior1 = target_end_date - pd.DateOffset(years=1)
        d0_prior1 = d0 - pd.DateOffset(years=1)
        T1, L1, r1 = compute_ratio(df, target_prior1, d0_prior1)

        # Compute 2-year ratio
        target_prior2 = target_end_date - pd.DateOffset(years=2)
        d0_prior2 = d0 - pd.DateOffset(years=2)
        T2, L2, r2 = compute_ratio(df, target_prior2, d0_prior2)

        # Blend ratios
        if r1 is not None and r2 is not None:
            r = 0.5 * r1 + 0.5 * r2
        elif r1 is not None:
            r = r1
        elif r2 is not None:
            r = r2
        else:
            r = None

        if r is not None:
            prediction = max(0.0, v0 * r)
        else:
            # Fallback: predict T1 if finite, else v0, else 0
            if T1 is not None and np.isfinite(T1):
                prediction = max(0.0, T1)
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