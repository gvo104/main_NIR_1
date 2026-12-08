"""
Season-intensity-adjusted seasonal naive for weekly US influenza hospital admissions.

Mechanism:
- Computes h = (target_end_date - last_obs_date).days / 7.0
- For short-lag origins (h <= 4): uses single most-recent YoY ratio with clip [0.3, 3.0]
  (same as parent).
- For long-lag origins (h > 4):
  a) Finds S_target via nearest observation within ±14 days of (target_end_date - 364d),
     expanding to ±28d if needed.
  b) Defines current season window: [last_obs_date - 182d, last_obs_date], finds current_peak.
  c) Defines last-year window: [last_obs_date - 364d - 182d, last_obs_date - 364d], finds last_year_peak.
  d) If both peaks found and last_year_peak > 0: intensity = clip(current_peak / last_year_peak, 0.5, 2.0);
     prediction = S_target * intensity.
  e) Fallback: prediction = S_target.

Applicability:
- For long-lag origins where the current flu season has peaked but the target is in the
  next season, the peak-to-peak ratio captures overall season intensity that persists
  into the target week.
- For short-lag origins, the single YoY ratio is more appropriate as the current
  observation is close to the target.

Fallback hierarchy:
1. If S_target not found within ±14 days, try ±28 days.
2. If still not found, use mean of observations in target month ± 1 month.
3. If that subset is empty, use overall mean.
4. If either peak not found or last_year_peak == 0, fall back to S_target.
5. If S_target is zero or not found, use overall mean.
6. Ensure prediction is finite and nonnegative.

Deviation from direction: None. Implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def find_max_in_window(df, start_date, end_date):
    """
    Find the maximum admissions value in df where date is within [start_date, end_date].
    Returns None if no observations exist in the window.
    """
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    subset = df[mask]
    if len(subset) == 0:
        return None
    return float(subset["admissions"].max())


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        h = (target_end_date - last_obs_date).days / 7.0

        # Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            if h <= 4:
                # Short-lag: single most recent YoY ratio
                obs_date = last_obs_date
                obs_value = last_obs_value

                # 52-week-prior reference date
                ref_date = obs_date - pd.Timedelta(days=364)
                ref_value = find_nearest_value(df, ref_date, window_days=14)

                if ref_value is not None and ref_value > 0:
                    ratio = obs_value / ref_value
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = S_target * ratio
                else:
                    # ref_value not found or zero: fall back to S_target
                    prediction = S_target
            else:
                # Long-lag: season-intensity-adjusted seasonal naive
                # Current season window: [last_obs_date - 182d, last_obs_date]
                current_start = last_obs_date - pd.Timedelta(days=182)
                current_end = last_obs_date
                current_peak = find_max_in_window(df, current_start, current_end)

                # Last-year window: [last_obs_date - 364d - 182d, last_obs_date - 364d]
                last_year_start = (
                    last_obs_date - pd.Timedelta(days=364) - pd.Timedelta(days=182)
                )
                last_year_end = last_obs_date - pd.Timedelta(days=364)
                last_year_peak = find_max_in_window(df, last_year_start, last_year_end)

                if (
                    current_peak is not None
                    and last_year_peak is not None
                    and last_year_peak > 0
                ):
                    intensity = current_peak / last_year_peak
                    intensity = float(np.clip(intensity, 0.5, 2.0))
                    prediction = S_target * intensity
                else:
                    # Fallback to parent: pure seasonal naive
                    prediction = S_target
        else:
            # Fallback: mean of observations in same month ± 1 month as target
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,
                target_month,
                (target_month % 12) + 1,
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
