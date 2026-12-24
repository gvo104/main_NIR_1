

```python
"""
Windowed ratio for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) Compute windowed ratio_forecast:
     - window_vals = last 4 admissions (or all if fewer than 4)
     - For each date in the window, find the closest observation within 28 days to (date - 364d)
     - window_ratio = mean(window_vals) / mean(window_base_vals)
     - ratio_forecast = window_ratio * target_analogue_val
     - Fallback to single-point ratio if any window base value is unavailable or mean <= 0
  b) Fit OLS linear regression on the last min(6, len(history)) observations (unchanged from parent)
  c) If n >= 3: forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast
  d) If n < 3: forecast = ratio_forecast (fallback)
- If h > 4 (long-lag): use parent's annual analogue logic unchanged.
- Clip to max(0, forecast). Write to ./working/prediction.json.

Rationale: The single-point ratio (last_obs/base_val) is high-variance when the
last observation deviates from the recent trend. A 4-week mean ratio reduces
this variance, lowering MAE on origins where the last week is atypical relative
to the preceding weeks.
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
            # Short-lag: blend windowed ratio-adjusted seasonal with linear trend

            # --- Part A: Windowed ratio-adjusted seasonal forecast ---
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            # Compute single-point ratio as fallback
            base_date_single = last_obs_date - pd.Timedelta(days=364)
            base_val_single, base_found_single = find_closest_obs(
                dates, admissions, base_date_single, max_days=28
            )
            if base_found_single and target_found and base_val_single > 0:
                single_ratio_forecast = (last_obs / base_val_single) * target_val
            else:
                single_ratio_forecast = last_obs

            # Try windowed ratio
            window_size = min(4, len(history))
            window_dates = dates.iloc[-window_size:]
            window_vals = admissions[-window_size:]

            window_base_vals = []
            window_ok = True
            for wd in window_dates:
                base_d = wd - pd.Timedelta(days=364)
                bv, found = find_closest_obs(dates, admissions, base_d, max_days=28)
                if not found:
                    window_ok = False
                    break
                window_base_vals.append(bv)

            if window_ok and target_found:
                mean_window_base = np.mean(window_base_vals)
                if mean_window_base > 0:
                    window_ratio = np.mean(window_vals) / mean_window_base
                    ratio_forecast = window_ratio * target_val
                else:
                    ratio_forecast = single_ratio_forecast
            else:
                ratio_forecast = single_ratio_forecast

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
                weeks_ahead = (target_end_date - last_obs_date).days / 7.0
                x_target = weeks_ahead + (n - 1)
                predicted = slope * x_target + intercept
                trend_forecast = max(0.0, predicted)

            # --- Part C: Blend ---
            if n >= 3:
                forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast
            else:
                forecast = ratio_forecast

        else:
            # Long-lag: annual analogue (parent logic)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```