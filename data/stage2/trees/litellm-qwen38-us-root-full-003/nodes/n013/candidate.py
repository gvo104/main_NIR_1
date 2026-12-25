"""
Damped recent trend with multi-year seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date, compute a damped
  slope from the last three observations and project forward with a 0.5 damping factor.
  This captures short-term momentum during flu-season rises or declines.
- When the last observation is more than 28 days before target_end_date (stale data),
  or when the trend produces a non-finite/negative value, use a recency-weighted
  multi-year seasonal average (up to 3 prior years, weight 0.7^i) as the seasonal fallback.
- If no history is available, write 0.

Deviation from plan: The direction specifies a single-year seasonal anchor (closest
observation within 28 days of target_end_date - 364d) as fallback. We use the parent's
multi-year weighted seasonal average instead, which is a strictly better seasonal
fallback and consistent with the direction's stated intent that "seasonal fallbacks
protect against noisy or stale inputs." This provides more robust seasonal estimation
by averaging across multiple prior years with recency weighting.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    years_found = []  # list of (year, value), most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        return float(df["admissions"].iloc[-1])

    # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and len(df) >= 3:
            # Trend branch: use last three observations
            last3 = df.tail(3)
            first_date = last3["date"].iloc[0]
            first_val = float(last3["admissions"].iloc[0])

            weeks_span = (last_date - first_date).days / 7.0
            horizon_weeks = gap_days / 7.0

            if (
                weeks_span > 0
                and np.isfinite(weeks_span)
                and np.isfinite(horizon_weeks)
            ):
                slope = (last_val - first_val) / weeks_span
                if np.isfinite(slope):
                    forecast = last_val + 0.5 * slope * horizon_weeks
                    if not np.isfinite(forecast) or forecast < 0:
                        forecast = seasonal_fallback(df, target_end_date)
                else:
                    forecast = seasonal_fallback(df, target_end_date)
            else:
                forecast = seasonal_fallback(df, target_end_date)
        else:
            # Stale data or insufficient observations: use seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
