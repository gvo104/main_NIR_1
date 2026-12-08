"""
Two-week smoothed seasonal ratio for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: Use two-week smoothed seasonal ratio.
  (1) Take the last 2 observations from the sorted history.
      If only 1 observation exists, fall back to parent's single-point ratio.
  (2) For each of the 2 recent observation dates d_i, find v1_i =
      closest obs to (d_i - 364 days) within 21 days.
  (3) For each of the 2 recent observation dates d_i, find v2_i =
      closest obs to (d_i + lag_days - 364 days) within 21 days.
  (4) Compute mean_v1 = mean of valid v1_i (not None, > 0);
      mean_v2 = mean of valid v2_i (not None).
  (5) If mean_v1 > 0 and mean_v2 is not None:
      ratio = mean_v2 / mean_v1, clipped to [0.2, 5.0]
      prediction = mean(obs_recent) * ratio
  (6) Fallback: if fewer than 2 valid v1 or v2 values, use parent's
      single-point ratio. If that also fails, use persistence.
- If lag_days > 28: Retain parent's seasonal-naive logic unchanged.

Applicability: For the 28 short-lag origins (80% of MAE contribution),
smoothing the ratio over two weeks reduces variance from a single anomalous
week on either side of the ratio. For long-lag origins, the seasonal naive
approach anchors to the correct seasonal level.

Deviation: None. Implements the direction as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=21):
    """Find the observation in df closest to target_date within max_days.
    Returns the admissions value or None if no observation is within range."""
    date_diff = (df["date"] - target_date).abs()
    within = date_diff <= pd.Timedelta(days=max_days)
    if not within.any():
        return None
    candidates = df[within]
    min_diff = (candidates["date"] - target_date).abs().min()
    closest = candidates[(candidates["date"] - target_date).abs() == min_diff]
    return float(closest["admissions"].iloc[0])


def parent_single_ratio(df, last_obs_date, last_obs_value, target_end_date):
    """Parent's single-point seasonal ratio for short-lag origins.
    Returns prediction or None if it cannot compute one."""
    seasonal_last_date = last_obs_date - pd.Timedelta(days=364)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)

    v1 = find_closest_obs(df, seasonal_last_date, max_days=21)
    v2 = find_closest_obs(df, seasonal_target_date, max_days=21)

    if v1 is not None and v1 > 0 and v2 is not None:
        ratio = v2 / v1
        ratio = float(np.clip(ratio, 0.2, 5.0))
        return last_obs_value * ratio
    else:
        return None


def seasonal_naive_long_lag(df, target_end_date):
    """Seasonal naive for long-lag origins (parent logic)."""
    seasonal_date = target_end_date - pd.Timedelta(days=364)
    date_diff = (df["date"] - seasonal_date).abs()

    within_14 = date_diff <= pd.Timedelta(days=14)
    if within_14.any():
        candidates = df[within_14]
        min_diff = (candidates["date"] - seasonal_date).abs().min()
        closest = candidates[(candidates["date"] - seasonal_date).abs() == min_diff]
        return float(closest["admissions"].iloc[0])
    else:
        within_28 = date_diff <= pd.Timedelta(days=28)
        if within_28.any():
            candidates = df[within_28]
            min_diff = (candidates["date"] - seasonal_date).abs().min()
            closest = candidates[(candidates["date"] - seasonal_date).abs() == min_diff]
            return float(closest["admissions"].iloc[0])
        else:
            # Fallback: mean of observations in same month ± 1 month
            target_month = target_end_date.month
            valid_months = set()
            for dm in [-1, 0, 1]:
                m = (target_month - 1 + dm) % 12 + 1
                valid_months.add(m)

            month_mask = df["date"].dt.month.isin(valid_months)
            if month_mask.any():
                return float(df.loc[month_mask, "admissions"].mean())
            else:
                # Overall mean
                return float(df["admissions"].mean())


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Two-week smoothed seasonal ratio for short-lag origins
            if len(df) >= 2:
                obs_recent = [
                    float(df["admissions"].iloc[-1]),
                    float(df["admissions"].iloc[-2]),
                ]
                recent_dates = [df["date"].iloc[-1], df["date"].iloc[-2]]

                v1_values = []
                v2_values = []

                for d_i in recent_dates:
                    # v1_i: closest obs to (d_i - 364 days) within 21 days
                    target_v1 = d_i - pd.Timedelta(days=364)
                    v1_i = find_closest_obs(df, target_v1, max_days=21)
                    if v1_i is not None and v1_i > 0:
                        v1_values.append(v1_i)

                    # v2_i: closest obs to (d_i + lag_days - 364 days) within 21 days
                    target_v2 = (
                        d_i + pd.Timedelta(days=lag_days) - pd.Timedelta(days=364)
                    )
                    v2_i = find_closest_obs(df, target_v2, max_days=21)
                    if v2_i is not None:
                        v2_values.append(v2_i)

                # Check if we have at least 2 valid values for each
                if len(v1_values) >= 2 and len(v2_values) >= 2:
                    mean_v1 = float(np.mean(v1_values))
                    mean_v2 = float(np.mean(v2_values))
                    if mean_v1 > 0:
                        ratio = mean_v2 / mean_v1
                        ratio = float(np.clip(ratio, 0.2, 5.0))
                        prediction = float(np.mean(obs_recent)) * ratio
                    else:
                        # Fallback to parent's single-point ratio
                        fallback = parent_single_ratio(
                            df, last_obs_date, last_obs_value, target_end_date
                        )
                        prediction = (
                            fallback if fallback is not None else last_obs_value
                        )
                else:
                    # Fallback to parent's single-point ratio
                    fallback = parent_single_ratio(
                        df, last_obs_date, last_obs_value, target_end_date
                    )
                    prediction = fallback if fallback is not None else last_obs_value
            else:
                # Only 1 observation exists: fall back to parent's single-point ratio
                fallback = parent_single_ratio(
                    df, last_obs_date, last_obs_value, target_end_date
                )
                prediction = fallback if fallback is not None else last_obs_value
        else:
            # Seasonal naive for long-lag origins (parent logic)
            prediction = seasonal_naive_long_lag(df, target_end_date)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
