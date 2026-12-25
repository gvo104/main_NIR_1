"""
Ratio-based seasonal shape projection for short-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag branch (target_lag_days <= 21): Uses the median ratio of recent observations to their
  52-week-prior counterparts to capture current-season intensity relative to last year. The ratio
  is applied to last year's target-week value (anchor_52), projecting along the curvilinear seasonal
  path during onset, peak, and decline phases.
- Long-lag branch (target_lag_days > 21): 52-week seasonal anchor scaled by a damped ratio of
  consecutive season peaks (unchanged from parent).

Short-lag branch details:
1. Find anchor_52: observation at target_end_date - 52 weeks (exact date match, nearest within 7 days,
   median in 48-56 week window, else fall through to damped trend).
2. For each of the last 4 observations, find its 52-week-prior observation (exact, nearest within 7 days).
   Collect pairs (this_val, last_val) where last_val > 0.
3. If at least 2 valid pairs AND anchor_52 found: ratio = median(this_val / last_val).
   prediction = anchor_52 * ratio.
4. Otherwise: fall back to damped linear trend (last 6 points, slope * 0.5 * lag_weeks + latest_val).
5. Cap prediction to [0, inf). If not finite, use latest_val.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def find_52w_prior(df, target_date):
    """Find the observation closest to target_date within 7 days. Returns value or None."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= 7]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


def find_anchor_52(df, target_end_date):
    """Find the 52-week anchor value for target_end_date. Returns value or None."""
    anchor_date = target_end_date - timedelta(weeks=52)

    exact = df[df["date"] == anchor_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])

    day_diff = (df["date"] - anchor_date).dt.days.abs()
    candidates = df[day_diff <= 7]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])

    lower = target_end_date - timedelta(weeks=56)
    upper = target_end_date - timedelta(weeks=48)
    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
    if not window.empty:
        return float(window["admissions"].median())

    return None


def damped_trend_fallback(df, latest_date, latest_val, target_lag_days):
    """Damped linear trend extrapolation from recent observations."""
    m = min(6, max(3, len(df)))
    m = min(m, len(df))
    recent = df.tail(m).reset_index(drop=True)

    if len(recent) < 2:
        return latest_val

    x = ((recent["date"] - latest_date).dt.days / 7.0).values
    y = recent["admissions"].values.astype(float)

    x_mean = x.mean()
    y_mean = y.mean()
    Sxx = ((x - x_mean) ** 2).sum()
    Sxy = ((x - x_mean) * (y - y_mean)).sum()

    if Sxx == 0:
        return latest_val

    slope = Sxy / Sxx
    prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
    if not np.isfinite(prediction):
        return latest_val
    return prediction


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
            # Short-lag: ratio-based seasonal shape projection
            if len(df) < 53:
                # Not enough data for ratio computation, use damped trend
                prediction = damped_trend_fallback(
                    df, latest_date, latest_val, target_lag_days
                )
            else:
                # Step a: Find anchor_52
                anchor_52 = find_anchor_52(df, target_end_date)

                # Step b: Collect ratio pairs from last 4 observations
                last_n = min(4, len(df))
                recent_obs = df.tail(last_n).reset_index(drop=True)

                ratio_pairs = []
                for _, row in recent_obs.iterrows():
                    obs_date = row["date"]
                    obs_val = float(row["admissions"])
                    prior_date = obs_date - timedelta(weeks=52)
                    prior_val = find_52w_prior(df, prior_date)
                    if prior_val is not None and prior_val > 0:
                        ratio_pairs.append(obs_val / prior_val)

                # Step c/d: Compute prediction
                if len(ratio_pairs) >= 2 and anchor_52 is not None:
                    ratio = float(np.median(ratio_pairs))
                    prediction = anchor_52 * ratio
                else:
                    prediction = damped_trend_fallback(
                        df, latest_date, latest_val, target_lag_days
                    )

                # Step e: Cap prediction
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = latest_val
        else:
            # Long-lag seasonal branch with season-strength ratio scaling (unchanged from parent)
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

            # Season-strength ratio scaling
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
