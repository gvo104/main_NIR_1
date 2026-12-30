

```python
"""
Nearest-point prior-year ratio with extreme-ratio blend for Texas influenza
hospital admissions.

Mechanism:
1. Read task.json and history.csv. Filter to date <= issue_date.
2. Find d0 (last non-NaN row) and v0.
3. Compute target_prior = target_end_date - 1 year and d0_prior = d0 - 1 year.
4. T = admissions of the single row nearest to target_prior (expanding windows
   7, 14, 21, 28, 35 days; tie-break to later date).
5. L = admissions of the single row nearest to d0_prior (same window expansion).
6. If L > 0 and T finite: r = T/L, clipped to [0.25, 4.0].
7. If 0.5 <= r <= 2.0: prediction = max(0, v0 * r).
8. If r > 2.0 or r < 0.5: prediction = max(0, 0.5 * v0 * r + 0.5 * T).
   This blends the ratio-based prediction with the absolute prior-year target
   level to reduce extrapolation risk when the ratio is extreme.
9. Fallbacks: if T missing, predict v0. If L missing or zero, predict T if
   available else v0. If no history, predict 0.

Rationale: The parent's ±14-day window averaging (MAE 377.46) underperformed
the single-nearest-point approach (n010, MAE 359.05) because averaging dilutes
the signal on steep seasonal curves. Reverting to single-point selection restores
precision. The extreme-ratio blend adds robustness when the current season is at
a very different scale than last year, preventing unreliable ratio extrapolation.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21, 28, 35)):
    """Find the single nearest row to target_date using expanding windows.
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
            # df is sorted by date, so last tied row is the later date
            return tied.iloc[-1]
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

    # Compute T: single nearest row to target_prior
    target_prior = target_end_date - pd.DateOffset(years=1)
    T = None
    t_row = find_nearest_row(df, target_prior, windows=(7, 14, 21, 28, 35))
    if t_row is not None and pd.notna(t_row["admissions"]):
        T = float(t_row["admissions"])

    if d0 is None:
        # d0 is missing: predict T if finite else 0
        if T is not None and np.isfinite(T):
            prediction = max(0.0, T)
        else:
            prediction = 0.0
    else:
        # Compute L: single nearest row to d0_prior
        d0_prior = d0 - pd.DateOffset(years=1)
        L = None
        l_row = find_nearest_row(df, d0_prior, windows=(7, 14, 21, 28, 35))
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
            if 0.5 <= r <= 2.0:
                prediction = max(0.0, v0 * r)
            else:
                # Extreme ratio: blend ratio prediction with absolute prior-year level
                prediction = max(0.0, 0.5 * v0 * r + 0.5 * T)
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