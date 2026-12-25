

```python
"""
Trend-dominant short-lag with seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 28):
    1. Compute persistence (last observed value).
    2. Compute trend_forecast: OLS linear extrapolation on last min(4, n) rows,
       extrapolated to target_end_date, clipped at 0.
    3. Compute seasonal_forecast: annual analogue (closest to target - 364 days)
       scaled by an average seasonal ratio from the last 3 observations.
    4. Check monotone condition: last 3 admissions are nondecreasing or nonincreasing.
    5. Check strong condition: |trend - persistence| >= 0.10 * max(persistence, 1)
       AND sign(trend - persistence) == sign(slope).
    6. If monotone AND strong: forecast = trend_forecast (trend is primary).
       Otherwise: forecast = 0.5 * trend_forecast + 0.5 * seasonal_forecast.

  - For long-lag origins (lag_days > 28):
    Retain the parent's interpolated persistence-analogue blend.

Rationale:
  When recent weekly influenza admissions show clear monotone momentum and the linear
  trend moves substantially (>=10%) away from the last value, the 50/50 seasonal-ratio
  blend dilutes the momentum signal. Making the trend primary in these cases should
  lower MAE relative to the parent's uniform blend.

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If fewer than 3 rows, trend = persistence.
  - If fewer than 2 valid seasonal ratios, seasonal_ratio = 1.0.
  - If annual analogue cannot be computed, seasonal = persistence.
  - If trend is nonfinite, trend = persistence.
  - Final forecast is clipped to >= 0 and nonfinite values replaced by persistence.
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
        # Short-lag branch: trend-dominant with seasonal fallback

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
            gap = (obs_date - prior_year_date).days
            if 357 <= gap <= 371 and prior_year_adm > 0:
                valid_ratios.append(obs_adm / prior_year_adm)

        if len(valid_ratios) >= 2:
            seasonal_ratio = float(np.mean(valid_ratios))
        else:
            seasonal_ratio = 1.0

        seasonal_forecast = seasonal_ratio * annual
        if not math.isfinite(seasonal_forecast):
            seasonal_forecast = persistence

        # --- Trend extrapolation ---
        n_window = min(4, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        slope = 0.0
        if n_window < 3:
            trend_forecast = persistence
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

        if not math.isfinite(trend_forecast):
            trend_forecast = persistence

        # --- Monotone check on last 3 rows ---
        n_mono = min(3, len(df))
        last_3 = df["admissions"].iloc[-n_mono:].values.astype(float)

        if n_mono == 3:
            is_monotone = (last_3[0] <= last_3[1] <= last_3[2]) or \
                          (last_3[0] >= last_3[1] >= last_3[2])
        else:
            is_monotone = False

        # --- Strong trend check ---
        diff = trend_forecast - persistence
        threshold = 0.10 * max(persistence, 1.0)
        if abs(diff) >= threshold:
            if slope > 0 and diff > 0:
                is_strong = True
            elif slope < 0 and diff < 0:
                is_strong = True
            else:
                is_strong = False
        else:
            is_strong = False

        # --- Final short-lag forecast ---
        if is_monotone and is_strong:
            forecast = trend_forecast
        else:
            forecast = 0.5 * trend_forecast + 0.5 * seasonal_forecast

    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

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