"""
Damped log-linear trend with multi-year seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch):
  Take the last up-to-4 observations where admissions > 0. If at least 3 are available,
  assign x = 0, 1, 2, ... in date order and fit OLS: log(admissions) ~ x. The slope s
  represents the weekly log-growth rate. The forecast is exp(log(last_positive_val) + 0.6 * s * horizon_weeks),
  where horizon_weeks is the number of weeks from the last positive observation to target_end_date,
  and the 0.6 damping factor prevents over-extrapolation as the season approaches its peak.
  This captures exponential growth during the rising phase better than a linear fit on the raw scale.
- If fewer than 3 positive values are available in the short-lag branch, fall back to the
  parent's damped linear trend (last 3 observations, 0.5 damping).
- When the last observation is more than 28 days before target_end_date (stale data),
  use a recency-weighted multi-year seasonal average (up to 3 prior years, weight 0.7^i).
- Final safety: clamp to [0, inf).

Deviation from plan: None. The implementation follows the direction exactly. The horizon
is computed from the last positive observation's date to target_end_date for consistency
with the value used in the log extrapolation.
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


def damped_linear_trend(df, target_end_date):
    """Parent's damped linear trend: last 3 observations, 0.5 damping. Returns None on failure."""
    if len(df) < 3:
        return None

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = (target_end_date - last_date).days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    return None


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
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and len(df) >= 3:
            # Short-lag branch: try log-linear trend
            # Take last up-to-4 observations where admissions > 0
            positive_df = df[df["admissions"] > 0].tail(4).reset_index(drop=True)

            if len(positive_df) >= 3:
                # Log-linear OLS fit
                y = np.log(positive_df["admissions"].values.astype(np.float64))
                x = np.arange(len(y), dtype=np.float64)

                x_mean = x.mean()
                y_mean = y.mean()
                denom = np.sum((x - x_mean) ** 2)

                if denom > 0 and np.isfinite(denom):
                    slope = np.sum((x - x_mean) * (y - y_mean)) / denom

                    if np.isfinite(slope):
                        last_pos_date = positive_df["date"].iloc[-1]
                        last_pos_val = float(positive_df["admissions"].iloc[-1])
                        horizon_weeks = (target_end_date - last_pos_date).days / 7.0

                        if np.isfinite(horizon_weeks) and horizon_weeks >= 0:
                            log_forecast = (
                                np.log(last_pos_val) + 0.6 * slope * horizon_weeks
                            )

                            if np.isfinite(log_forecast):
                                forecast = float(np.exp(log_forecast))
                                if not np.isfinite(forecast) or forecast < 0:
                                    lt = damped_linear_trend(df, target_end_date)
                                    forecast = (
                                        lt
                                        if lt is not None
                                        else seasonal_fallback(df, target_end_date)
                                    )
                            else:
                                lt = damped_linear_trend(df, target_end_date)
                                forecast = (
                                    lt
                                    if lt is not None
                                    else seasonal_fallback(df, target_end_date)
                                )
                        else:
                            lt = damped_linear_trend(df, target_end_date)
                            forecast = (
                                lt
                                if lt is not None
                                else seasonal_fallback(df, target_end_date)
                            )
                    else:
                        lt = damped_linear_trend(df, target_end_date)
                        forecast = (
                            lt
                            if lt is not None
                            else seasonal_fallback(df, target_end_date)
                        )
                else:
                    lt = damped_linear_trend(df, target_end_date)
                    forecast = (
                        lt if lt is not None else seasonal_fallback(df, target_end_date)
                    )
            else:
                # Fewer than 3 positive values: fall back to damped linear trend
                lt = damped_linear_trend(df, target_end_date)
                forecast = (
                    lt if lt is not None else seasonal_fallback(df, target_end_date)
                )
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
