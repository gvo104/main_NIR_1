

```python
"""
Guarded four-week long-lag YoY scaling for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28): retain the parent's trend-extrapolated persistence logic.
     - Fit OLS on last min(6, n) observations.
     - If R² >= 0.3 and slope > 0, blend 50/50 with seasonal analogue.
     - Otherwise fall back to 0.8*last_obs + 0.2*seasonal_analogue.
  4. For long-lag (lag_days > 28):
     a. Find target anchor a = row closest to (target_end_date - 364 days) within 21 days.
        If missing, forecast = last_obs.
     b. Find prior_last = row closest to (last_obs_date - 364 days) within 21 days.
        If missing, nonfinite, or <= 0, set point_ratio = 1.
     c. Otherwise point_ratio = last_obs_val / prior_last.
     d. If point_ratio is nonfinite or outside [0.67, 1.5], use fixed blend:
        forecast = 0.2 * last_obs + 0.8 * a
     e. If point_ratio is inside [0.67, 1.5]:
        - Compute current_mean = mean of last up to 4 rows ending at last_obs.
        - For each date in that window, find nearest row to (date - 364 days) within 21 days.
        - If fewer than 1 prior value found or prior_mean <= 0 or nonfinite, use fixed blend.
        - Otherwise: ratio = current_mean / prior_mean, clip to [0.67, 1.5],
          shrunk = 1 + (ratio - 1) / 3, forecast = 0.2 * last_obs + 0.8 * shrunk * a.
  5. Clip final forecast to finite nonnegative. Write ./working/prediction.json.

Applicability: All 35 rolling forecast origins. The guarded four-week scaling is only
active for long-lag origins (lag_days > 28) where same-calendar anchors are available.

Deviation from parent: The parent used a single-point YoY ratio (last_obs / prior_last)
shrunk toward 1 by factor 1/3 with a wide clip [0.5, 2.0]. This direction adds a guard:
if the point ratio is extreme (outside [0.67, 1.5]), it falls back to the fixed 0.2/0.8
blend without any scaling. When the point ratio is within the guard, it uses a four-week
smoothed ratio (mean of last 4 weeks / mean of their prior-year counterparts) for more
stable scaling. This reduces variance on origins where spring weeks produce noisy
single-point YoY ratios (e.g., small denominators in early-season data).
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest(df, target_date, max_gap_days=21):
    """Find the row in df closest to target_date within max_gap_days.
    Returns (value, gap_days) or (None, None) if no match within gap."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    gap = int(date_diffs.min().days)
    if gap > max_gap_days:
        return None, None
    return float(df.loc[idx, "admissions"]), gap


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: empty history
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Handle edge case: single row
    if len(df) == 1:
        forecast = float(df.iloc[-1]["admissions"])
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    seasonal_analogue_val, _ = find_nearest(df, seasonal_target, max_gap_days=21)

    if lag_days <= 28:
        # Short-lag: trend extrapolation (parent logic unchanged)
        n = min(6, len(df))

        if n < 3:
            if seasonal_analogue_val is None:
                forecast = last_obs_val
            else:
                forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
        else:
            x = np.arange(n, dtype=float)
            y = df["admissions"].iloc[-n:].values.astype(float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                forecast = last_obs_val
            else:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean

                y_pred = intercept + slope * x
                SS_res = np.sum((y - y_pred) ** 2)
                SS_tot = np.sum((y - y_mean) ** 2)

                if SS_tot == 0:
                    r_squared = 0.0
                else:
                    r_squared = 1.0 - SS_res / SS_tot

                if r_squared < 0.3 or slope < 0:
                    if seasonal_analogue_val is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
                else:
                    x_target = (n - 1) + lag_days / 7.0
                    trend_forecast = intercept + slope * x_target

                    if seasonal_analogue_val is None:
                        forecast = trend_forecast
                    else:
                        forecast = 0.5 * trend_forecast + 0.5 * seasonal_analogue_val
    else:
        # Long-lag: guarded four-week YoY scaling
        if seasonal_analogue_val is None:
            # Missing target anchor: fall back to last_obs
            forecast = last_obs_val
        else:
            a = seasonal_analogue_val

            # Find prior_last = row closest to (last_obs_date - 364 days)
            s_target = last_obs_date - pd.Timedelta(days=364)
            prior_last, s_gap = find_nearest(df, s_target, max_gap_days=21)

            if prior_last is None or not np.isfinite(prior_last) or prior_last <= 0:
                point_ratio = 1.0
            else:
                point_ratio = last_obs_val / prior_last
                if not np.isfinite(point_ratio):
                    point_ratio = 1.0

            # Guard: if point_ratio is outside [0.67, 1.5], use fixed blend
            if not np.isfinite(point_ratio) or point_ratio < 0.67 or point_ratio > 1.5:
                forecast = 0.2 * last_obs_val + 0.8 * a
            else:
                # Point ratio is within guard: compute four-week smoothed ratio
                window_size = min(4, len(df))
                current_window = df.iloc[-window_size:]

                current_mean = float(current_window["admissions"].mean())

                # For each date in current window, find nearest row to (date - 364 days)
                prior_values = []
                for _, row in current_window.iterrows():
                    row_date = row["date"]
                    prior_target = row_date - pd.Timedelta(days=364)
                    prior_val, _ = find_nearest(df, prior_target, max_gap_days=21)
                    if prior_val is not None and np.isfinite(prior_val):
                        prior_values.append(prior_val)

                if len(prior_values) < 1:
                    # No prior values found: use fixed blend
                    forecast = 0.2 * last_obs_val + 0.8 * a
                else:
                    prior_mean = float(np.mean(prior_values))
                    if not np.isfinite(prior_mean) or prior_mean <= 0:
                        forecast = 0.2 * last_obs_val + 0.8 * a
                    else:
                        ratio = current_mean / prior_mean
                        if not np.isfinite(ratio):
                            forecast = 0.2 * last_obs_val + 0.8 * a
                        else:
                            ratio = float(np.clip(ratio, 0.67, 1.5))
                            shrunk = 1.0 + (ratio - 1.0) / 3.0
                            forecast = 0.2 * last_obs_val + 0.8 * shrunk * a

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```