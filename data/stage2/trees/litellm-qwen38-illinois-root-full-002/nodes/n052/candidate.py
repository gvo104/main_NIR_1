"""
Rising-trend short-lag extrapolation for weekly Illinois influenza hospital
admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28:
    - Default: persistence (last observed value).
    - If the last 3 observations are strictly increasing and span > 0 days:
      * Fit a least-squares slope (per day) over those 3 points.
      * If slope > 0: raw = base + slope * target_lag_days.
      * Cap: S = admissions of the observation closest to
        (target_end_date - 364 days) within 14 days, if available.
        cap = max(base, S) if S exists; else cap = base + 3*(max(last3)-min(last3)).
        If cap < base, cap = base.
      * prediction = min(raw, cap).
    - Fallback to base if fewer than 3 rows, not strictly increasing,
      span <= 0, slope <= 0, target_lag_days <= 0, or any value nonfinite.
  - If target_lag_days > 28: single-year 52-week seasonal analogue (parent logic).

Rationale:
  On rising pre-season origins (e.g., late Oct / early Nov), the last 3 weeks
  show a clear upward trend that pure persistence under-forecasts. A linear
  extrapolation with a seasonal cap avoids over-shooting while capturing the
  rising phase. The cap ensures the forecast does not exceed what was seen
  last year at the same time or a reasonable multiple of the recent range.

Applicability:
  - Short-lag origins (lag <= 28 days) with a strict 3-week rise:
    trend extrapolation with seasonal cap.
  - Short-lag origins without a strict rise: persistence (parent behavior).
  - Long-lag origins (lag > 28 days): single-year 52-week analogue (parent).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            base = float(df["admissions"].iloc[-1])
            prediction = base  # default: persistence

            # Try rising-trend extrapolation
            if n_rows >= 3 and target_lag_days > 0:
                last3 = df.tail(3)
                vals = last3["admissions"].values.astype(float)
                dates = last3["date"].values

                # Check strictly increasing
                if vals[0] < vals[1] < vals[2]:
                    # Date span in days
                    span_days = (pd.Timestamp(dates[2]) - pd.Timestamp(dates[0])).days
                    if span_days > 0:
                        # Fit least-squares slope per day
                        x = np.array(
                            [
                                (pd.Timestamp(d) - pd.Timestamp(dates[0])).days
                                for d in dates
                            ],
                            dtype=float,
                        )
                        y = vals
                        x_mean = x.mean()
                        y_mean = y.mean()
                        denom = np.sum((x - x_mean) ** 2)
                        if denom > 0:
                            slope = np.sum((x - x_mean) * (y - y_mean)) / denom
                            if slope > 0 and np.isfinite(slope):
                                raw = base + slope * target_lag_days
                                if np.isfinite(raw):
                                    # Find S: closest observation to
                                    # target_end_date - 364 within 14 days
                                    anchor = target_end_date - pd.Timedelta(days=364)
                                    date_diffs = (df["date"] - anchor).abs()
                                    within_14 = date_diffs <= pd.Timedelta(days=14)
                                    if within_14.any():
                                        idx = date_diffs[within_14].idxmin()
                                        S = float(df.loc[idx, "admissions"])
                                        cap = max(base, S)
                                    else:
                                        cap = base + 3.0 * (vals.max() - vals.min())
                                    if cap < base:
                                        cap = base
                                    prediction = min(raw, cap)
            # End rising-trend branch

        else:
            # Long-lag: single-year 52-week seasonal analogue (parent logic)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            within_7 = date_diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = date_diffs[within_7].idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                within_14 = date_diffs <= pd.Timedelta(days=14)
                if within_14.any():
                    idx = date_diffs[within_14].idxmin()
                    prediction = float(df.loc[idx, "admissions"])
                else:
                    target_month = target_end_date.month
                    mask = df["date"].dt.month == target_month
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
