"""
Multi-point recency-weighted ratio scaling for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch),
  take the last up-to-3 observations. For each observation i (i=0 is most recent),
  compute anchor_i = date_i - 364 days, find the closest prior-year observation
  within 21 days (py_i), and compute ratio_i = obs_i / py_i.
  The forecast is the recency-weighted average of these ratios (weights 0.7^i)
  multiplied by the prior-year value at the target week (target_end_date - 364 days).
- This smooths noise from individual weekly fluctuations while preserving the ratio
  mechanism's capture of relative seasonal intensity, particularly during the rapid
  rise phase where week-to-week variation is large.
- When the last observation is more than 28 days before target_end_date (stale data),
  or when len(df) < 2, use seasonal_fallback (recency-weighted multi-year average).
- If py_target is not found or is zero, fall back to damped_trend.
- If no valid ratios exist (but py_target is valid), fall back to seasonal_fallback.
- Final safety: clamp to [0, inf).

Deviation from plan: None material. Implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])
    ty = int(target_iso[0])

    years_found = []

    for Y in range(ty - 1, ty - 4, -1):
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    if not years_found:
        return float(df["admissions"].iloc[-1])

    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def damped_trend(df, target_end_date):
    """Damped linear trend from last 3 observations with 0.5 damping factor."""
    if len(df) < 3:
        return float(df["admissions"].iloc[-1])

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = gap_days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    return seasonal_fallback(df, target_end_date)


def find_prior_year_value(df, anchor_date, max_days=21):
    """Find the observation closest to anchor_date within max_days. Returns value or None."""
    date_diffs = (df["date"] - anchor_date).abs()
    min_diff = date_diffs.min()

    if min_diff <= pd.Timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_date).days

        if gap_days > 28 or len(df) < 2:
            forecast = seasonal_fallback(df, target_end_date)
        else:
            # Short-lag branch: multi-point recency-weighted ratio scaling
            n_obs = min(3, len(df))
            last_obs = df.tail(n_obs).reset_index(drop=True)

            # Find prior-year value at target
            py_target_anchor = target_end_date - pd.Timedelta(days=364)
            py_target = find_prior_year_value(df, py_target_anchor, max_days=21)

            # For each of the last up-to-3 observations, compute ratio
            # i=0 is most recent, i=1 is second-to-last, i=2 is third-to-last
            valid_ratios = []
            valid_weights = []

            for i in range(n_obs):
                idx = (
                    n_obs - 1 - i
                )  # index into last_obs (0=oldest, n_obs-1=most recent)
                obs_date = last_obs["date"].iloc[idx]
                obs_val = float(last_obs["admissions"].iloc[idx])

                anchor = obs_date - pd.Timedelta(days=364)
                py_i = find_prior_year_value(df, anchor, max_days=21)

                if py_i is not None and py_i > 0:
                    ratio_i = obs_val / py_i
                    w_i = 0.7**i
                    valid_ratios.append(ratio_i)
                    valid_weights.append(w_i)

            # Determine forecast based on availability
            if py_target is not None and py_target > 0:
                if len(valid_ratios) >= 1:
                    weighted_sum = sum(
                        w * r for w, r in zip(valid_weights, valid_ratios)
                    )
                    weight_total = sum(valid_weights)
                    forecast = (weighted_sum / weight_total) * py_target

                    if not np.isfinite(forecast) or forecast < 0:
                        forecast = damped_trend(df, target_end_date)
                else:
                    # No valid ratios at all, but py_target is valid
                    forecast = seasonal_fallback(df, target_end_date)
            else:
                # py_target not found or zero: fall back to damped trend
                forecast = damped_trend(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
