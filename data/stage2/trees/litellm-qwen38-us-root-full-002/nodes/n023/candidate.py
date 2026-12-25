"""
Season-strength ratio scaling for long-lag anchor in weekly US influenza hospital admissions forecasting.

Mechanism:
- Short-lag branch (target_lag_days <= 21): Damped linear trend extrapolation from recent observations.
- Long-lag branch (target_lag_days > 21): 52-week seasonal anchor scaled by a damped ratio of
  consecutive season peaks to account for season-to-season severity shifts.

Long-lag branch details:
1. Compute 52-week anchor (exact date match, nearest within 7 days, median in 48-56 week window, else latest_val).
2. Define recent_season_window = [latest_date - 26 weeks, latest_date] and
   prior_season_window = [latest_date - 52 weeks, latest_date - 26 weeks].
3. recent_peak = max(admissions) in recent_season_window; prior_peak = max(admissions) in prior_season_window.
4. If both peaks exist and prior_peak > 0: ratio = recent_peak / prior_peak;
   adj = 1 + 0.3 * (ratio - 1); cap adj to [0.5, 2.0].
5. prediction = anchor * adj.
6. Fallback: if either peak window is empty or prior_peak == 0, use raw anchor (no scaling).

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag damped trend branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                x = ((recent["date"] - latest_date).dt.days / 7.0).values
                y = recent["admissions"].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = ((x - x_mean) ** 2).sum()
                Sxy = ((x - x_mean) * (y - y_mean)).sum()

                if Sxx == 0:
                    prediction = latest_val
                else:
                    slope = Sxy / Sxx
                    prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                    if not np.isfinite(prediction):
                        prediction = latest_val
        else:
            # Long-lag seasonal branch with season-strength ratio scaling
            # Step 1: Compute 52-week anchor
            anchor_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_date]
            if not exact.empty:
                anchor = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    anchor = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        anchor = float(window["admissions"].median())
                    else:
                        anchor = latest_val

            # Step 2-5: Season-strength ratio scaling
            recent_season_start = latest_date - timedelta(weeks=26)
            prior_season_start = latest_date - timedelta(weeks=52)
            prior_season_end = latest_date - timedelta(weeks=26)

            recent_window = df[
                (df["date"] >= recent_season_start) & (df["date"] <= latest_date)
            ]
            prior_window = df[
                (df["date"] >= prior_season_start) & (df["date"] <= prior_season_end)
            ]

            if not recent_window.empty and not prior_window.empty:
                recent_peak = float(recent_window["admissions"].max())
                prior_peak = float(prior_window["admissions"].max())

                if prior_peak > 0:
                    ratio = recent_peak / prior_peak
                    adj = 1.0 + 0.3 * (ratio - 1.0)
                    adj = max(0.5, min(2.0, adj))
                    prediction = anchor * adj
                else:
                    prediction = anchor
            else:
                prediction = anchor

            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
