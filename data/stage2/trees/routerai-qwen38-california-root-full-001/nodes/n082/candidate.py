"""
Short-lag damped seasonal ratio for weekly CA flu admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- If n==0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28 (short-lag branch):
  1. prior_target = target_end_date - 364 days.
  2. Find closest finite historical row to prior_target within 14 days.
     If found: py_target = that row's admissions.
     If not found: prediction = last_val (persistence fallback).
  3. For each of the last 8 finite observations, compute its prior-year
     counterpart date (obs_date - 364 days). Find closest finite historical
     row to that counterpart within 14 days. If found and counterpart > 0:
     record ratio = obs_admissions / counterpart_admissions.
  4. If at least 2 valid ratios: median_ratio = median(ratios),
     ratio_forecast = median_ratio * py_target.
     prediction = 0.5 * ratio_forecast + 0.5 * last_val.
  5. If fewer than 2 valid ratios: prediction = 0.8 * last_val + 0.2 * py_target.
- If lag_days > 28 (long-lag branch, unchanged from parent):
  prior_date = target_end_date - 364 days.
  Find closest finite historical row within 21 days.
  If found: prediction = 0.5 * py_val + 0.5 * last_val.
  Else: prediction = last_val.
- Final safety: clamp to max(0, prediction); if not finite, use median of
  finite admissions or 0.

Applicability: The seasonal ratio captures whether the current season is running
above or below last year's pace, which is more informative than a fixed level
offset. Damping with the last value at 50/50 controls ratio noise. Expected
modest MAE reduction on short-lag origins where the current season is
consistently offset from last year.

Deviation: None. Implementation follows the direction exactly.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_closest(df_finite, target_date, max_days=14):
    """Find the closest finite historical row to target_date within max_days.
    Returns (date, admissions) or (None, None) if no match within tolerance."""
    date_diffs = (df_finite["date"] - pd.Timestamp(target_date)).abs()
    idx = date_diffs.idxmin()
    distance_days = date_diffs.iloc[idx]
    if distance_days <= pd.Timedelta(days=max_days):
        return df_finite["date"].iloc[idx], float(df_finite["admissions"].iloc[idx])
    return None, None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter for finite admissions
        df_finite = df[df["admissions"].notna()].copy()
        df_finite = df_finite[np.isfinite(df_finite["admissions"])].reset_index(
            drop=True
        )

        if len(df_finite) == 0:
            prediction = 0.0
        else:
            last_obs_date = df_finite["date"].iloc[-1]
            last_val = float(df_finite["admissions"].iloc[-1])
            lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

            if lag_days <= 28:
                # Short-lag branch: damped seasonal ratio
                prior_target = target_end_date - timedelta(days=364)
                py_date, py_target = find_closest(df_finite, prior_target, max_days=14)

                if py_target is None:
                    # No prior-year target available: persistence fallback
                    prediction = last_val
                else:
                    # Compute ratios for last 8 finite observations
                    ratios = []
                    last_8 = df_finite.tail(8)
                    for _, row in last_8.iterrows():
                        obs_date = row["date"].to_pydatetime()
                        obs_adm = float(row["admissions"])
                        counterpart_date = obs_date - timedelta(days=364)
                        c_date, c_adm = find_closest(
                            df_finite, counterpart_date, max_days=14
                        )
                        if c_adm is not None and c_adm > 0:
                            ratios.append(obs_adm / c_adm)

                    if len(ratios) >= 2:
                        median_ratio = float(np.median(ratios))
                        ratio_forecast = median_ratio * py_target
                        prediction = 0.5 * ratio_forecast + 0.5 * last_val
                    else:
                        # Fewer than 2 valid ratios: fall back to parent formula
                        prediction = 0.8 * last_val + 0.2 * py_target
            else:
                # Long-lag branch (same as parent)
                prior_date = target_end_date - timedelta(days=364)
                py_date, py_val = find_closest(df_finite, prior_date, max_days=21)

                if py_val is not None:
                    prediction = 0.5 * py_val + 0.5 * last_val
                else:
                    prediction = last_val

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0:
            finite_vals = df["admissions"].dropna()
            finite_vals = finite_vals[np.isfinite(finite_vals)]
            if len(finite_vals) > 0:
                prediction = float(finite_vals.median())
            else:
                prediction = 0.0
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
