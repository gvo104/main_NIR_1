"""
Adaptive trend-seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins): compute a linear slope from the
  last two observations, extrapolate to the target date (clamped nonnegative),
  and blend with the seasonal naive using an adaptive weight.
- The adaptive weight is determined by the coefficient of variation (CV) of
  week-over-week changes in the last min(6, n) observations:
  * CV < 0.5  -> weight_trend = 0.7 (consistent trend, trust it more)
  * CV > 1.5  -> weight_trend = 0.3 (noisy trend, rely on seasonal anchor)
  * otherwise -> weight_trend = 0.5 (moderate, equal blend)
- If target_lag_days > 14 (long-lag origins): use seasonal naive alone.

Deviation note: The planner's control check claims CV > 1.5 for changes
[77, -33, 17, 32, 87], but the actual computation yields CV ≈ 1.21
(population std / |mean| = 43.4 / 36). The formula as specified in the
implementation instructions is implemented faithfully; the check's expected
threshold crossing does not materialize for this particular input, so the
adaptive weight remains 0.5 and the forecast equals the parent's 445.

Applicability: During rapid seasonal transitions with inconsistent week-over-week
momentum, the adaptive mechanism reduces over-reliance on a noisy 2-point slope,
shifting weight toward the seasonal anchor. When momentum is consistent, it
increases trust in the trend extrapolation.
"""

import json
import math
import os

import numpy as np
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
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: adaptive trend-seasonal blend
            if n >= 2:
                second_last_obs = float(df.iloc[-2]["admissions"])
                second_last_date = df.iloc[-2]["date"]
                weeks_between = (last_obs_date - second_last_date).days / 7.0
                if weeks_between == 0.0:
                    weeks_between = 1.0
                slope = (last_obs - second_last_obs) / weeks_between
                weeks_to_target = max(0.0, target_lag_days) / 7.0
                trend_estimate = last_obs + slope * weeks_to_target
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            # Compute adaptive weight based on CV of week-over-week changes
            if n < 2:
                weight_trend = 0.0
            else:
                # Take last min(6, n) rows
                k = min(6, n)
                recent_values = df["admissions"].iloc[-k:].values.astype(float)
                # Compute differences between consecutive values
                changes = np.diff(recent_values)

                if len(changes) < 2:
                    # Not enough changes to compute meaningful CV
                    weight_trend = 0.5
                else:
                    mean_changes = float(np.mean(changes))
                    std_changes = float(np.std(changes))  # ddof=0 (population std)
                    cv = std_changes / (abs(mean_changes) + 1e-9)

                    if cv < 0.5:
                        weight_trend = 0.7
                    elif cv > 1.5:
                        weight_trend = 0.3
                    else:
                        weight_trend = 0.5

            prediction = (
                weight_trend * trend_estimate + (1.0 - weight_trend) * seasonal_naive
            )
        else:
            # Long-lag: seasonal naive only
            prediction = seasonal_naive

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
