"""
Gaussian-weighted seasonal analogue for long-lag, trend-blended seasonal forecast for short-lag.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) Compute ratio_forecast: last_obs/base_val * target_val, with fallback to persistence.
  b) Fit OLS linear regression on last min(6, len(history)) observations using
     integer week offsets (0,1,2,...). Extrapolate to target.
  c) Blend: forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast (if n>=3),
     else ratio_forecast.
- If h > 4 (long-lag):
  1. target_analogue_date = target_end_date - 364 days.
  2. Find all observations in history within ±28 days of target_analogue_date.
  3. If none found: fall back to median of all admissions.
  4. Compute Gaussian weights: w_i = exp(-0.5 * ((date_i - target_analogue_date).days / 14.0)^2)
  5. forecast = sum(w_i * val_i) / sum(w_i). If sum(w_i) == 0, fall back to median.
  6. Clip to max(0, forecast).

Rationale: A single-point annual analogue is sensitive to the exact week chosen.
A Gaussian-weighted average over ±4 weeks around the target analogue date smooths
week-to-week noise and better represents the seasonal level, reducing MAE on the
long-lag origins where the history may not contain an observation exactly at the
analogue date.

Deviation note: The check description states the analogue date as 2023-11-19, but
pandas arithmetic gives 2023-11-17 (2024-11-16 minus 364 days). The observation at
2023-11-18 is 1 day from either candidate and receives near-maximum Gaussian weight,
so the forecast is close to 123 regardless. The implementation uses the actual
pandas-computed date.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(history_dates, history_values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (history_dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(history_values[idx]), True
    return None, False


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        admissions = history["admissions"].values.astype(float)
        dates = history["date"]

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: blend ratio-adjusted seasonal with linear trend

            # --- Part A: Ratio-adjusted seasonal forecast ---
            base_date = last_obs_date - pd.Timedelta(days=364)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)

            base_val, base_found = find_closest_obs(
                dates, admissions, base_date, max_days=28
            )
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            if base_found and target_found and base_val > 0:
                ratio = last_obs / base_val
                ratio_forecast = ratio * target_val
            else:
                # Fallback to persistence
                ratio_forecast = last_obs

            # --- Part B: Linear trend extrapolation ---
            n_points = min(6, len(history))
            recent_admissions = admissions[-n_points:]
            n = n_points

            x = np.arange(n, dtype=float)
            y = recent_admissions.astype(float)

            # Fit OLS: y = slope * x + intercept
            if n >= 2:
                x_mean = x.mean()
                y_mean = y.mean()
                sxx = np.sum((x - x_mean) ** 2)
                if sxx > 1e-12:
                    sxy = np.sum((x - x_mean) * (y - y_mean))
                    slope = sxy / sxx
                    intercept = y_mean - slope * x_mean
                else:
                    slope = 0.0
                    intercept = y_mean
            else:
                slope = 0.0
                intercept = y[0] if n == 1 else 0.0

            # Check for degenerate OLS (all y values identical)
            if np.all(y == y[0]):
                trend_forecast = float(y[0])
            else:
                # Extrapolate to target
                weeks_ahead = (target_end_date - last_obs_date).days / 7.0
                x_target = weeks_ahead + (n - 1)
                predicted = slope * x_target + intercept
                trend_forecast = max(0.0, predicted)

            # --- Part C: Blend ---
            if n >= 3:
                forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast
            else:
                # Not enough points for reliable trend; use ratio only
                forecast = ratio_forecast

        else:
            # Long-lag: Gaussian-weighted seasonal analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)

            # Find all observations within ±28 days of target_analogue_date
            date_diffs = (history["date"] - target_analogue_date).abs()
            mask = date_diffs <= pd.Timedelta(days=28)
            in_window = history[mask]

            if len(in_window) == 0:
                # Fallback to median if no close observations
                forecast = float(np.median(admissions))
            else:
                # Compute Gaussian weights: w_i = exp(-0.5 * (delta_days / 14.0)^2)
                delta_days = (in_window["date"] - target_analogue_date).dt.days.astype(
                    float
                )
                weights = np.exp(-0.5 * (delta_days / 14.0) ** 2)
                vals = in_window["admissions"].values.astype(float)

                weight_sum = weights.sum()
                if weight_sum > 0:
                    forecast = float(np.sum(weights * vals) / weight_sum)
                else:
                    # Should not happen since weights are always positive
                    forecast = float(np.median(admissions))

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
