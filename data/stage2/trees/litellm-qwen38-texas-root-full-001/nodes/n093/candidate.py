"""
Multiplicative ratio-based YoY seasonal adjustment for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Compute lag = (target_end_date - last_obs_date).days.
- Compute seasonal_ref = target_end_date - 364 days; find closest history row -> seasonal_target.
- Compute last_year_recent_ref = last_obs_date - 364 days; find closest history row -> seasonal_recent, record distance.
- If lag <= 14 AND distance <= 14 days AND seasonal_recent > 10:
    prediction = last_obs_value * (seasonal_target / seasonal_recent)
- If lag <= 14 but seasonal_recent <= 10 or distance > 14:
    Fall back to blend: 0.5 * median_last_4 + 0.5 * seasonal_naive_mean_pm7
- If lag > 14:
    prediction = mean of rows within +/-7 days of seasonal_ref (or last_obs_value if none)
- Ensure prediction is finite and nonnegative.

Rationale: During seasonal transitions, the multiplicative ratio captures proportional
seasonal acceleration better than additive changes. When the current season's level
differs from last year's, the ratio scales the seasonal change proportionally to the
current level, avoiding over/under-prediction of the absolute jump.

Control check (target_end_date=2024-11-23, last_obs=2024-11-09, value=182):
  lag=14, seasonal_ref=2023-11-25 (value=534), last_year_recent_ref=2023-11-11
  (value=427), ratio=534/427~1.2506, prediction=182*1.2506~227.6.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find closest row to seasonal_ref
        diffs_seasonal = (df["date"] - seasonal_ref).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_target = float(df.loc[idx_seasonal, "admissions"])

        # Compute last_year_recent_ref: 364 days before last observation
        last_year_recent_ref = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to last_year_recent_ref
        diffs_recent = (df["date"] - last_year_recent_ref).abs()
        idx_recent = diffs_recent.idxmin()
        seasonal_recent = float(df.loc[idx_recent, "admissions"])
        recent_dist = diffs_recent[idx_recent]

        # Main mechanism: multiplicative YoY ratio
        if (
            target_lag_days <= 14
            and recent_dist <= pd.Timedelta(days=14)
            and seasonal_recent > 10
        ):
            prediction = last_obs_value * (seasonal_target / seasonal_recent)
        elif target_lag_days <= 14:
            # Fallback for short lag when ratio is unreliable: blend
            within_7 = (df["date"] - seasonal_ref).abs() <= pd.Timedelta(days=7)
            if within_7.any():
                seasonal_estimate = float(df.loc[within_7, "admissions"].mean())
            else:
                seasonal_estimate = last_obs_value

            k = min(4, n)
            recent_level = float(df["admissions"].iloc[-k:].median())

            prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
        else:
            # Long lag: use seasonal naive
            within_7 = (df["date"] - seasonal_ref).abs() <= pd.Timedelta(days=7)
            if within_7.any():
                prediction = float(df.loc[within_7, "admissions"].mean())
            else:
                prediction = last_obs_value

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
