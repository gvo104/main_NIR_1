#!/usr/bin/env python3
"""
Exponential Growth Trend for Short-Lag: one-week-ahead forecasting of weekly
Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28: use long-lag annual analogue logic (unchanged from parent).
- If lag_days <= 28 and len(df) >= 4:
  a. Take the last min(6, len(df)) observations.
  b. If at least 4 of these values are >= 5 and all are > 0:
     Fit log-linear model y = exp(a + b*x) via numpy polyfit on (x, log(y)).
     If b > 0 (accelerating):
       - Compute trend_exp = exp(a + b * x_target)
       - Find seasonal analogue: observation closest to (target_end_date - 364 days) within ±14 days.
       - If seasonal found: forecast = 0.6 * trend_exp + 0.4 * seasonal
       - Else: forecast = trend_exp
     If b <= 0 or result non-finite: fall back to parent's linear trend + seasonal blend.
  c. If fewer than 4 values >= 5 or any value is 0 or polyfit fails:
     fall back to parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) in [2, 3]: use parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- Fallback for empty df: forecast = 0.0.
- All forecasts clamped to max(0, value).

Deviation from plan: The plan specifies fitting on all n values in the window.
If any value is 0, log(0) is undefined, so we fall back to the linear trend.
This is a necessary guard against undefined behavior. Additionally, we check
that the exponential result is finite before using it.
"""

import json
import os
import numpy as np
import pandas as pd


def _linear_trend_blend(df, target_end_date):
    """Parent's linear trend + seasonal blend for short-lag cases."""
    n = min(6, len(df))
    window = df.iloc[-n:].reset_index(drop=True)
    y = window["admissions"].values.astype(float)
    first_date = window.iloc[0]["date"]
    x = np.arange(n, dtype=float)

    try:
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs
        x_target = (target_end_date - first_date).days / 7.0
        trend = slope * x_target + intercept
        trend = max(0.0, float(trend))
    except Exception:
        trend = max(0.0, float(df.iloc[-1]["admissions"]))

    # Find seasonal analogue
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        seasonal = float(df.loc[closest_idx, "admissions"])
        forecast = 0.6 * trend + 0.4 * seasonal
    else:
        forecast = trend

    return max(0.0, float(forecast))


def _long_lag_forecast(df, target_end_date):
    """Long-lag: annual analogue logic (parent's approach)."""
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()

    # Try ±7 days first
    mask_7 = date_diffs <= pd.Timedelta(days=7)
    if mask_7.any():
        candidates = df[mask_7]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    else:
        # Try ±14 days
        mask_14 = date_diffs <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14]
            closest_idx = (candidates["date"] - anchor).abs().idxmin()
            return float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of observations in the same month of the prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1

            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            if month_mask.any():
                return float(df.loc[month_mask, "admissions"].median())
            else:
                # Last resort: overall median
                return float(df["admissions"].median()) if len(df) > 0 else 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 4:
            # Try exponential growth trend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)
            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            used_exp = False
            if np.sum(y >= 5) >= 4 and np.all(y > 0):
                try:
                    log_y = np.log(y)
                    coeffs = np.polyfit(x, log_y, 1)
                    b, a = coeffs  # polyfit returns [slope, intercept]
                    if b > 0:
                        x_target = (target_end_date - first_date).days / 7.0
                        trend_exp = float(np.exp(a + b * x_target))
                        if np.isfinite(trend_exp) and trend_exp >= 0:
                            # Find seasonal analogue
                            anchor = target_end_date - pd.Timedelta(days=364)
                            date_diffs = (df["date"] - anchor).abs()
                            mask = date_diffs <= pd.Timedelta(days=14)

                            if mask.any():
                                candidates = df[mask]
                                closest_idx = (
                                    (candidates["date"] - anchor).abs().idxmin()
                                )
                                seasonal = float(df.loc[closest_idx, "admissions"])
                                forecast = 0.6 * trend_exp + 0.4 * seasonal
                            else:
                                forecast = trend_exp

                            forecast = max(0.0, float(forecast))
                            used_exp = True
                except Exception:
                    pass

            if not used_exp:
                # Fall back to parent's linear trend + seasonal blend
                forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) >= 2:
            # Short-lag with 2-3 observations: use parent's linear trend + seasonal blend
            forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
            forecast = _long_lag_forecast(df, target_end_date)
            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
