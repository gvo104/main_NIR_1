#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for Short-Lag Origins.

Mechanism: For short-lag origins (gap between last observation and target date
≤ 21 days), we compute a ratio of the current season's recent level to the
prior year's same-period level, then apply that ratio to the prior year's
target-period value. This captures both the seasonal shape (from the prior
year target) and the current season's relative intensity (from the ratio).

For long-lag origins (gap > 21 days), we use the 52-week seasonal analogue
directly (target_end_date - 364 days, 14-day tolerance, fallback to mean of
last 4 observations).

Applicability: The ratio branch is most useful during active flu seasons when
the current season's intensity differs from the prior year. It avoids the
over-prediction of a raw analogue (when this season is weaker) and the noise
amplification of a pure trend extrapolation.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        d_last = df["date"].iloc[-1]
        gap_days = (target_end_date - d_last.to_pydatetime()).days

        if 0 <= gap_days <= 21:
            # Short-lag: Seasonal Ratio Scaling
            v_last = float(df["admissions"].iloc[-1])

            # Step 2: d_pl = last_obs_date - 364 days
            d_pl = d_last.to_pydatetime() - timedelta(days=364)
            v_prior_last = find_analogue_value(
                df, pd.Timestamp(d_pl), tolerance_days=14
            )

            # Step 3: d_pt = target_end_date - 364 days
            d_pt = target_end_date - timedelta(days=364)
            v_prior_target = find_analogue_value(
                df, pd.Timestamp(d_pt), tolerance_days=14
            )

            # Step 4: Compute ratio-scaled prediction
            if (
                v_prior_last is not None
                and v_prior_last > 0
                and v_prior_target is not None
            ):
                prediction = (v_last / v_prior_last) * v_prior_target
            else:
                # Step 5: Fallback to 52-week analogue or mean of last 4
                if v_prior_target is not None:
                    prediction = v_prior_target
                else:
                    last_n = min(4, len(df))
                    prediction = float(df["admissions"].tail(last_n).mean())

            # Clamp to 0 if negative
            if prediction < 0:
                prediction = 0.0
        else:
            # Long-lag: 52-week seasonal analogue directly
            d0 = target_end_date - timedelta(days=364)
            v1 = find_analogue_value(df, pd.Timestamp(d0), tolerance_days=14)

            if v1 is not None:
                prediction = v1
            else:
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
