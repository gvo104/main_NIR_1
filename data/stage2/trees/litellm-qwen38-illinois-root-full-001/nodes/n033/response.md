

```python
"""
Geometric Trend for Rising Phase – Phase-Adaptive SWLY/Trend Blend.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days. Find the closest row within ±7 days.
  2. Compute a trend forecast from the last min(6, n) observations:
     a. Fit a linear OLS trend to get this_year_slope (b coefficient).
     b. If this_year_slope > 2 (clearly rising) AND all recent values > 0:
        - Use the last 3 observations for a geometric rate:
          geo_rate = (y_last / y_first) ** (1 / 2)
        - Cap geo_rate at 3.0.
        - geo_forecast = y_last * geo_rate ** weeks_ahead
        - Use geo_forecast as the trend component.
     c. Otherwise (flat, declining, or zeros present):
        - Use the linear trend forecast (a + b * (n_use - 1 + weeks_ahead)).
  3. Phase-adaptive blending (for lag_days <= 60):
     a. Find the closest neighbor within ±14 days of swly_date (excluding SWLY row).
     b. Compute last_year_slope from the neighbor.
     c. Determine weight:
        - If |last_year_slope| < 3 or |this_year_slope| < 3: swly_weight = 0.5
        - Else if same sign: swly_weight = 0.6
        - Else: swly_weight = 0.4
     d. forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast
  4. For long-lag origins (lag_days > 60): use SWLY only.
  5. If no SWLY value: use trend_forecast alone.
  6. Clamp to >= 0.

Rationale:
  During the flu ramp-up phase, admissions grow approximately exponentially,
  not linearly. A geometric extrapolation from the last 3 points better captures
  the acceleration, reducing under-prediction on short-lag origins during the
  rising phase. The geometric rate is capped at 3.0 to prevent explosion on
  noisy data.

Deviation from parent:
  - Replaces the linear trend component with a geometric (exponential) trend
    when the recent slope is clearly positive (> 2/week) and all recent values
    are strictly positive. All other logic (SWLY anchoring, phase-adaptive
    weights, long-lag behavior) is preserved from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        swly_value = float(history.loc[min_diff_idx, "admissions"])
        swly_idx = min_diff_idx
    else:
        swly_value = None
        swly_idx = None

    # Step 2: Compute trend forecast from last min(6, n) observations
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        trend_forecast = last_obs_value
        this_year_slope = 0.0
    else:
        y = recent["admissions"].values.astype(float)
        x = np.arange(n_use, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
            a = y_mean
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean

        weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
        this_year_slope = b

        # Geometric trend for rising phase
        use_geometric = False
        if b > 2 and np.all(y > 0) and n_use >= 3:
            # Use last 3 observations for geometric rate
            y_last3 = y[-3:]
            if y_last3[0] > 0 and y_last3[-1] > 0:
                geo_rate = (y_last3[-1] / y_last3[0]) ** (1.0 / 2.0)
                geo_rate = min(geo_rate, 3.0)
                geo_forecast = y_last3[-1] * (geo_rate ** weeks_ahead)
                geo_forecast = max(0.0, geo_forecast)
                use_geometric = True

        if use_geometric:
            trend_forecast = geo_forecast
        else:
            trend_forecast = a + b * (n_use - 1 + weeks_ahead)
            trend_forecast = max(0.0, trend_forecast)

    # Step 3: Phase-adaptive blending
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is not None:
        if lag_days > 60:
            # Long lag: trend is unreliable, use SWLY only
            forecast = swly_value
        else:
            # Compute last_year_slope from closest neighbor
            last_year_slope = None
            # Find neighbors within ±14 days of swly_date, excluding the SWLY row itself
            neighbor_mask = (history["date"] - swly_date).abs() <= pd.Timedelta(days=14)
            neighbor_mask.loc[swly_idx] = False
            neighbors = history[neighbor_mask]

            if len(neighbors) >= 1:
                # Use the closest neighbor
                neighbor_date_diffs = (neighbors["date"] - swly_date).abs()
                closest_neighbor_idx = neighbor_date_diffs.idxmin()
                neighbor_date = history.loc[closest_neighbor_idx, "date"]
                neighbor_value = float(history.loc[closest_neighbor_idx, "admissions"])
                weeks_between = abs((neighbor_date - swly_date).days) / 7.0

                if weeks_between > 0:
                    # Compute slope in the time direction (positive = rising)
                    if neighbor_date < swly_date:
                        # Neighbor is before SWLY: slope going forward into SWLY
                        last_year_slope = (swly_value - neighbor_value) / weeks_between
                    else:
                        # Neighbor is after SWLY: slope going forward from SWLY
                        last_year_slope = (neighbor_value - swly_value) / weeks_between

            # Determine phase-adaptive weight
            if (
                last_year_slope is None
                or abs(last_year_slope) < 3
                or abs(this_year_slope) < 3
            ):
                swly_weight = 0.5
            elif np.sign(last_year_slope) == np.sign(this_year_slope):
                swly_weight = 0.6
            else:
                swly_weight = 0.4

            forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast
    else:
        # Fallback: no SWLY available, use trend
        forecast = trend_forecast

    # Step 4: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```