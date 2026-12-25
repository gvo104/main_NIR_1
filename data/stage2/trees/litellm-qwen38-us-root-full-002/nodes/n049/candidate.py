"""
Direct 52/104-week anchor ratio for long-lag weekly US influenza hospital admissions forecasting.

Mechanism:
- Short-lag branch (target_lag_days <= 21): Damped linear trend extrapolation from recent observations.
- Long-lag branch (target_lag_days > 21): 52-week seasonal anchor scaled by a direct ratio of
  the 52-week anchor to the 104-week anchor, comparing the same calendar point across
  consecutive seasons to isolate pure severity change without phase contamination.

Long-lag branch details:
1. Compute anchor_52: exact date at target_end_date - 52 weeks, nearest within 7 days,
   median in 48-56 week window, else latest_val.
2. Compute anchor_104: exact date at target_end_date - 104 weeks, nearest within 7 days,
   median in [target_end_date - 108w, target_end_date - 100w], else None.
3. If anchor_104 is not None and anchor_104 > 0:
   ratio = anchor_52 / anchor_104
   adj = 1.0 + 0.2 * (ratio - 1.0), capped to [0.7, 1.5]
   prediction = anchor_52 * adj
4. Else: prediction = anchor_52 (raw anchor, no scaling).
5. Cap prediction to [0, inf). If not finite, use latest_val.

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
            # Long-lag seasonal branch with 52/104-week anchor ratio
            # Step 1: Compute anchor_52
            anchor_52_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_52_date]
            if not exact.empty:
                anchor_52 = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_52_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    anchor_52 = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        anchor_52 = float(window["admissions"].median())
                    else:
                        anchor_52 = latest_val

            # Step 2: Compute anchor_104
            anchor_104_date = target_end_date - timedelta(weeks=104)

            exact_104 = df[df["date"] == anchor_104_date]
            if not exact_104.empty:
                anchor_104 = float(exact_104.iloc[0]["admissions"])
            else:
                day_diff_104 = (df["date"] - anchor_104_date).dt.days.abs()
                candidates_104 = df[day_diff_104 <= 7]
                if not candidates_104.empty:
                    best_idx_104 = day_diff_104[candidates_104.index].idxmin()
                    anchor_104 = float(df.loc[best_idx_104, "admissions"])
                else:
                    lower_104 = target_end_date - timedelta(weeks=108)
                    upper_104 = target_end_date - timedelta(weeks=100)
                    window_104 = df[
                        (df["date"] >= lower_104) & (df["date"] <= upper_104)
                    ]
                    if not window_104.empty:
                        anchor_104 = float(window_104["admissions"].median())
                    else:
                        anchor_104 = None

            # Step 3-4: Apply ratio or fallback
            if anchor_104 is not None and anchor_104 > 0:
                ratio = anchor_52 / anchor_104
                adj = 1.0 + 0.2 * (ratio - 1.0)
                adj = max(0.7, min(1.5, adj))
                prediction = anchor_52 * adj
            else:
                prediction = anchor_52

            if not np.isfinite(prediction) or prediction < 0:
                prediction = latest_val if np.isfinite(latest_val) else 0.0

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
