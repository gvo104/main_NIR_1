

```python
"""
Long-lag prior-year target-phase analogue for weekly US influenza hospital admissions forecasting.

Mechanism:
  - Compute lag_days from the last observed date to target_end_date.
  - Compute annual_analogue: the observation closest to (target_end_date - 364 days).
    If fewer than 53 rows, fall back to the most recent prior-year ISO-week match.
    If annual is nonfinite, fall back to persistence.

  - For long-lag origins (lag_days >= 150):
    The last observation is from the prior season's tail (5-7 months before target)
    and is a poor one-week-ahead level for the next season. Override the parent's
    interpolated persistence-analogue blend and set forecast = annual directly
    (zero persistence weight). This anchors the forecast to the prior-year
    target-phase value, which is a much better analogue for the upcoming season.

  - For short-lag origins (lag_days <= 28):
    1. Compute seasonal_ratio from the last 3 observations vs their prior-year matches.
    2. seasonal_forecast = seasonal_ratio * annual_analogue.
    3. trend_forecast: linear extrapolation on last 4 points.
    4. Blend: forecast = 0.5 * seasonal_forecast + 0.5 * trend_forecast.

  - For medium-lag origins (28 < lag_days < 150):
    Retain parent's interpolated persistence-analogue blend.

Fallbacks:
  - If fewer than 2 valid ratio pairs, seasonal_ratio = 1.0 (neutral).
  - If annual_analogue cannot be computed, seasonal_forecast = persistence.
  - If history has 0 rows, prediction is 0.0.
  - Ensure output is finite and nonnegative.

Deviation from parent:
  - When lag_days >= 150, the parent still blends 20% persistence (w_p = 0.2).
    This implementation sets persistence weight to zero, using the annual analogue
    exclusively. Rationale: at 203-day lag, the last observation (e.g., 2024-04-27
    = 2337 after a spring decline) is from a completely different seasonal phase
    than the target (e.g., 2023-11-18 = 3422 in the fall rise), so persistence
    introduces bias.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: seasonal ratio + trend blend

        # --- Seasonal ratio computation ---
        n_ratio = min(3, len(df))
        last_n = df.iloc[-n_ratio:]

        valid_ratios = []
        for _, row in last_n.iterrows():
            obs_date = row["date"]
            obs_adm = float(row["admissions"])
            prior_year_target = obs_date - pd.Timedelta(days=364)

            # Find closest observation to prior_year_target
            date_diffs = (df["date"] - prior_year_target).abs()
            closest_idx = date_diffs.idxmin()
            prior_year_adm = float(df.loc[closest_idx, "admissions"])
            prior_year_date = df.loc[closest_idx, "date"]

            # Verify the closest observation is truly a prior-year match
            # (within 364 ± 7 days)
            gap = (obs_date - prior_year_date).days
            if 357 <= gap <= 371 and prior_year_adm > 0:
                valid_ratios.append(obs_adm / prior_year_adm)

        if len(valid_ratios) >= 2:
            seasonal_ratio = float(np.mean(valid_ratios))
        else:
            seasonal_ratio = 1.0

        seasonal_forecast = seasonal_ratio * annual

        # --- Trend extrapolation ---
        n_window = min(4, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        if n_window < 3:
            trend_forecast = float(window["admissions"].mean())
        else:
            first_date = window["date"].iloc[0]
            x = (window["date"] - first_date).dt.days.values.astype(float)
            y = window["admissions"].values.astype(float)

            slope, intercept = np.polyfit(x, y, 1)
            target_x = float((target_end_date - first_date).days)

            trend_extrap = slope * target_x + intercept

            if trend_extrap < 0:
                trend_extrap = 0.0

            window_mean = float(y.mean())
            if slope < 0 and trend_extrap < window_mean:
                trend_extrap = window_mean

            trend_forecast = trend_extrap

        # Blend seasonal and trend components
        forecast = 0.5 * seasonal_forecast + 0.5 * trend_forecast

    elif lag_days >= 150:
        # Long-lag override: use annual analogue exclusively (zero persistence)
        # The last observation is from the prior season's tail and is a poor
        # level predictor for the next season's target phase.
        forecast = annual

    else:
        # Medium-lag branch (28 < lag_days < 150): parent's interpolated blend
        w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        w_p = max(0.0, min(1.0, w_p))
        forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```