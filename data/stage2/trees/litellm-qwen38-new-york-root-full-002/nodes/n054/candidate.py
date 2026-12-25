"""
Multiplicative seasonal ratio for short-lag; unscaled 364-day analogue for long-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  a. Find observation closest to (last_date - 364 days) within 28 days. Call it seasonal_last (value sl_val).
  b. Find observation closest to (target_end_date - 364 days) within 28 days. Call it seasonal_target (value st_val).
  c. If sl_val exists and sl_val > 0 and st_val exists:
       ratio = last_val / sl_val
       prediction = st_val * ratio
  d. Else (fallback): use parent's 3-week damped trend:
       Find obs closest to (last_date - 21 days), slope = (last_val - val_3_ago) / 3.0,
       prediction = last_val + 0.5 * max(0, slope).
       If < 4 rows, use last_val + 0.5 * max(0, last_val - prev_val). If 1 row, use last_val.
- Long-lag (lag_days > 60): Find the closest observation to target_end_date - 364 days
  within 28 days. Fallbacks: median in target month of prev year, median of all, then 0.

Rationale: The ratio of last week's admissions to its 364-day seasonal analogue captures
this year's relative intensity; applying that ratio to the target's seasonal analogue
preserves seasonal shape (onset, peak, decline) better than linear trend extrapolation.

Control check (short_lag case):
- last_date=2024-11-09, last_val=55, lag_days=14 <= 60
- seasonal_last anchor = 2024-11-09 - 364d = 2023-11-10; closest obs = 2023-11-11 (value 88)
- seasonal_target anchor = 2024-11-23 - 364d = 2023-11-24; closest obs = 2023-11-25 (value 178)
- ratio = 55/88 = 0.625, prediction = 178 * 0.625 = 111.25
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(dates, values, anchor, max_days=28):
    """Find the observation closest to anchor date within max_days.
    Returns the value or None if no observation is within range."""
    date_diff = (dates - anchor).abs()
    mask = date_diff <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = date_diff[mask]
    closest_idx = candidates.idxmin()
    return float(values[closest_idx])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = dates.iloc[-1]
        last_val = float(values[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: Multiplicative seasonal ratio
            # a. Find obs closest to (last_date - 364 days) within 28 days
            seasonal_last_anchor = last_date - pd.Timedelta(days=364)
            sl_val = find_closest_obs(dates, values, seasonal_last_anchor, max_days=28)

            # b. Find obs closest to (target_end_date - 364 days) within 28 days
            seasonal_target_anchor = target_end_date - pd.Timedelta(days=364)
            st_val = find_closest_obs(
                dates, values, seasonal_target_anchor, max_days=28
            )

            # c. If both exist and sl_val > 0, use multiplicative ratio
            if sl_val is not None and sl_val > 0 and st_val is not None:
                ratio = last_val / sl_val
                forecast = st_val * ratio
            else:
                # d. Fallback: parent's 3-week damped trend
                if len(df) >= 4:
                    anchor = last_date - pd.Timedelta(days=21)
                    date_diff = (dates - anchor).abs()
                    closest_idx = date_diff.idxmin()
                    val_3_ago = float(values[closest_idx])
                    slope = (last_val - val_3_ago) / 3.0
                    forecast = last_val + 0.5 * max(0.0, slope)
                elif len(df) >= 2:
                    prev_val = float(values[-2])
                    forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
                else:
                    forecast = last_val
        else:
            # LONG-LAG: 364-day analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Find closest row within 28 days of anchor
            mask = date_diff <= pd.Timedelta(days=28)
            if mask.any():
                candidates = date_diff[mask]
                closest_idx = candidates.idxmin()
                forecast = float(values[closest_idx])

            # Fallback: median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Fallback: 0
            if forecast is None:
                forecast = 0.0

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
