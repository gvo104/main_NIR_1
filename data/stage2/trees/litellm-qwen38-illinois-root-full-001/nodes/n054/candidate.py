#!/usr/bin/env python3
"""
Short-lag seasonal trend-persistence blend for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2:
  (1) Trend: take last min(4, len) rows, fit degree-1 polynomial with x=0..n-1,
      extrapolate to x_target = (target_end_date - first_window_date).days / 7.
      Clamp to max(0, predicted).
  (2) Persistence: last observed admissions value.
  (3) Seasonal: anchor = target_end_date - 364 days. Find closest observation
      within 7 days, else within 14 days, else median of prior-year rows in
      target month, else median of all rows.
  (4) If seasonal found: forecast = 0.40*trend + 0.30*persistence + 0.30*seasonal
      If seasonal missing: forecast = 0.5*trend + 0.5*persistence
  (5) Clamp to >= 0.
- If lag_days <= 28 and len(df) == 1: use that single value.
- If lag_days > 28: annual analogue logic (closest to target_end_date - 364
  with ±7 then ±14 tolerance, then same-month prior-year median, then overall median).
- Fallback: if any value is NaN or Inf, fall back to 0.5*trend + 0.5*persistence
  when available, otherwise 0.

Deviation from parent (n026-d000): The short-lag branch now incorporates a
seasonal (prior-year same-week) component with weight 0.30, reducing the trend
weight from 0.5 to 0.40 and persistence from 0.5 to 0.30. This captures the
annual component that the parent's pure trend-persistence blend misses when
recent momentum is below the prior-year seasonal level.
"""

import json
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

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: seasonal trend-persistence blend
            n = min(4, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]

            # x = week index (0-based from oldest in window)
            x = np.arange(n, dtype=float)

            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs

            # Extrapolate to target_end_date
            x_target = (target_end_date - first_date).days / 7.0
            trend_forecast = slope * x_target + intercept
            trend_forecast = max(0.0, float(trend_forecast))

            # Persistence
            persistence = float(df.iloc[-1]["admissions"])

            # Seasonal: anchor = target_end_date - 364 days
            anchor = target_end_date - pd.Timedelta(days=364)
            seasonal = None

            # Try ±7 days
            date_diffs = (df["date"] - anchor).abs()
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                seasonal = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    seasonal = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of prior-year rows in target month
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1
                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        seasonal = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: median of all rows
                        seasonal = float(df["admissions"].median())

            # Check for NaN/Inf in any component
            vals = [trend_forecast, persistence, seasonal]
            if any(np.isnan(v) or np.isinf(v) for v in vals):
                if (
                    not np.isnan(trend_forecast)
                    and not np.isinf(trend_forecast)
                    and not np.isnan(persistence)
                    and not np.isinf(persistence)
                ):
                    forecast = 0.5 * trend_forecast + 0.5 * persistence
                else:
                    forecast = 0.0
            elif seasonal is not None:
                forecast = 0.40 * trend_forecast + 0.30 * persistence + 0.30 * seasonal
            else:
                forecast = 0.5 * trend_forecast + 0.5 * persistence

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (unchanged from parent)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1
                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
