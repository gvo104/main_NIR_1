"""
Prior-year ratio seasonal scale for Texas influenza hospital admissions.

Mechanism: The forecast uses a prior-year ratio to scale the latest observation
to estimate the seasonal step to the target week. Specifically:
- T = nearest historical observation to (target_end_date - 1 year)
- L = nearest historical observation to (d0 - 1 year), where d0 is the latest observation date
- r = T / L (truncated to [0.25, 4])
- prediction = max(0, v0 * r)

The "nearest" search uses expanding windows of 7, 14, and 21 days around the
target date; ties in distance are broken by the later date.

This respects the better last-observation signal while incorporating seasonal
progression information from the prior year. It makes predictions vary with
target_end_date rather than simply repeating the latest value.

Rationale: Short-lag origins (14 days ahead) benefit from this because the
prior-year ratio captures the seasonal step between the latest week and the
target week, which a pure persistence forecast would miss.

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

    # Compute T: nearest kept row to (target_end_date - 1 year)
    target_prior = target_end_date - pd.DateOffset(years=1)
    t_row = find_nearest_row(df, target_prior)

    if d0 is None:
        # d0 is missing: predict T if finite else 0
        if t_row is not None and pd.notna(t_row["admissions"]):
            prediction = max(0.0, float(t_row["admissions"]))
        else:
            prediction = 0.0
    else:
        # Compute L: nearest kept row to (d0 - 1 year)
        d0_prior = d0 - pd.DateOffset(years=1)
        l_row = find_nearest_row(df, d0_prior)

        if (
            v0 is not None
            and np.isfinite(v0)
            and t_row is not None
            and pd.notna(t_row["admissions"])
            and l_row is not None
            and pd.notna(l_row["admissions"])
            and float(l_row["admissions"]) > 0
        ):
            T = float(t_row["admissions"])
            L = float(l_row["admissions"])
            r = T / L
            r = max(0.25, min(4.0, r))
            prediction = max(0.0, v0 * r)
        else:
            # Fallback: predict T if finite, else v0 if finite, else 0
            if t_row is not None and pd.notna(t_row["admissions"]):
                prediction = max(0.0, float(t_row["admissions"]))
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
