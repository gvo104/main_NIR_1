

```python
"""
Holt linear-trend extrapolation for short-lag, multi-year seasonal median for long-lag.

Mechanism:
  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21 (short-lag):
     - Take the last min(6, len(series)) observations.
     - Fit a simple linear regression x=[0,1,...,n-1], y=admissions.
     - steps_ahead = round(gap_days / 7).
     - prediction = intercept + slope * (n_fit - 1 + steps_ahead).
     - Fallback: if slope non-finite or n_fit < 2, use last observation.
  4. If gap_days > 21 (long-lag):
     - For each unique year in the series, find the observation closest to
       (year, target_month, target_day). Include only if within ±35 days.
     - prediction = median of collected values.
     - Fallback: if no values found, use last observation.
  5. Clip to max(0, prediction). If non-finite, set to 0.

Rationale: For short-lag origins during seasonal transitions, a linear trend fit
captures momentum that pure persistence misses (e.g., flu onset shows accelerating
growth). For long-lag origins, the median of all available observations at the same
calendar position across years is more robust than a single 52-week analogue.

Deviation from direction: Added a ±35-day tolerance for the seasonal median to avoid
including observations that are far from the target calendar position (e.g., if the
series ends in April but the target is in October, the April observation is not a
valid seasonal analogue for that year).
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def short_lag_forecast(series, gap_days):
    """Linear trend extrapolation using last n_fit observations."""
    n_fit = min(6, len(series))
    if n_fit < 2:
        return float(series.iloc[-1])

    y = series.iloc[-n_fit:].values.astype(float)
    x = np.arange(n_fit, dtype=float)

    # Manual least squares via np.polyfit (degree 1)
    slope, intercept = np.polyfit(x, y, 1)

    if not np.isfinite(slope) or not np.isfinite(intercept):
        return float(series.iloc[-1])

    steps_ahead = round(gap_days / 7)
    prediction_x = (n_fit - 1) + steps_ahead
    prediction = intercept + slope * prediction_x

    return prediction


def long_lag_forecast(series, target_end_date):
    """Multi-year seasonal median: median of observations at same calendar position."""
    target_month = target_end_date.month
    target_day = target_end_date.day

    values = []
    for year in sorted(set(series.index.year)):
        try:
            target_in_year = pd.Timestamp(year=year, month=target_month, day=target_day)
        except ValueError:
            # Handle edge cases like Feb 29 in non-leap years
            continue

        if len(series) == 0:
            continue

        idx = series.index.get_indexer([target_in_year], method="nearest")[0]
        if idx >= 0:
            obs_date = series.index[idx]
            if abs((obs_date - target_in_year).days) <= 35:
                values.append(float(series.iloc[idx]))

    if len(values) == 0:
        return float(series.iloc[-1])

    return float(np.median(values))


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            prediction = short_lag_forecast(series, gap_days)
        else:
            prediction = long_lag_forecast(series, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```