"""
Short-lag lead-week seasonal ratio for weekly Texas influenza hospital admissions.

Mechanism:
- Read task.json and history.csv; sort by date; filter rows to date <= issue_date
  (or date <= target_end_date if no issue_date).
- Compute lag_days = (target_end_date - last_date).days.
- Compute seasonal_ref = target_end_date - 364 days.
- seasonal_estimate = admissions of the single closest row to seasonal_ref
  (ties broken by earliest date).
- If lag_days <= 14:
  - current_lead = admissions at last_date.
  - prev_lead_date = seasonal_ref - lag_days days.
  - prev_lead = admissions of closest row to prev_lead_date (ties by earliest date).
  - If current_lead <= 0 or prev_lead <= 0: fall back to parent blend
    0.5*median(last min(4,n)) + 0.5*seasonal_estimate.
  - Otherwise: ratio = clip(current_lead/prev_lead, 0.25, 4.0);
    prediction = seasonal_estimate * ratio.
- If lag_days > 14: prediction = seasonal_estimate.

Deviation from parent (n044): Replaces the parent's additive 0.5*recent_median +
0.5*seasonal blend for short lags with a multiplicative seasonal-ratio approach
that uses the prior season's week-by-week shape scaled by the current season's
relative intensity at the same phase. This should reduce MAE on the 28 short-lag
origins when the current season is clearly above or below the prior year.

Control check: target_end_date=2024-11-23, last_obs=2024-11-09, lag=14,
seasonal_ref=2023-11-25, seasonal_estimate=534, current_lead=182,
prev_lead_date=2023-11-11, prev_lead=427,
ratio=182/427≈0.4262, prediction=534*0.4262≈227.61.
"""

import json
import math
import os

import pandas as pd


def find_closest(df, ref_date):
    """Return the admissions value of the row closest to ref_date.
    Ties broken by earliest date (first in date-sorted df).
    Returns None if df is empty."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - ref_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    # df is sorted by date, so iloc[0] gives the earliest date on ties
    return float(candidates.iloc[0]["admissions"])


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date", None)

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: keep rows with date <= issue_date if issue_date exists,
    # otherwise date <= target_end_date
    if issue_date is not None:
        cutoff = pd.Timestamp(issue_date)
    else:
        cutoff = target_end_date
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_date).days

        # Seasonal reference: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Seasonal estimate: closest row to seasonal_ref
        seasonal_estimate = find_closest(df, seasonal_ref)
        if seasonal_estimate is None:
            seasonal_estimate = 0.0

        if lag_days <= 14:
            current_lead = float(df.iloc[-1]["admissions"])
            prev_lead_date = seasonal_ref - pd.Timedelta(days=lag_days)
            prev_lead = find_closest(df, prev_lead_date)

            if (
                prev_lead is None
                or prev_lead <= 0
                or current_lead is None
                or current_lead <= 0
            ):
                # Fallback to parent short-lag blend
                k = min(4, n)
                recent_level = float(df["admissions"].iloc[-k:].median())
                prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
            else:
                ratio = current_lead / prev_lead
                ratio = max(0.25, min(4.0, ratio))
                prediction = seasonal_estimate * ratio
        else:
            prediction = seasonal_estimate

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
