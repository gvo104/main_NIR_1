

```python
"""
Pure seasonal analogue for long-lag origins in weekly Illinois influenza
hospital admissions forecasting.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days > 21 (long-lag branch):
     - Compute analogue_date = target_end_date - 364 days.
     - Find the closest observation to analogue_date in the series.
     - If found within ±7 days, use that value directly as the prediction
       (raw analogue, no ratio adjustment).
     - If no observation within ±7 days, try target_end_date - 365 days.
     - If still not found, fall back to persistence (last observed value).
  4. If gap_days <= 21 (short-lag branch):
     - Compute one-step linear trend extrapolation from last min(4, n) obs.
     - Compute persistence (last observed value).
     - prediction = 0.6 * trend_pred + 0.4 * persistence.
  5. Fallbacks: empty series → 0. No analogue found → persistence.
     Clip final prediction to max(0, value) and ensure finite.

Rationale:
  For long-lag origins (gap > 21 days), the parent's 4-point trend
  extrapolation from stale data (e.g., April peak decline) is unreliable,
  and the multiplicative ratio (recent_mean/base_mean) is computed at
  mismatched seasonal positions, inflating the forecast. Using the raw
  52-week analogue value directly removes both sources of bias.

Control check:
  target_end_date = 2024-11-16, last_obs = 2024-04-27 (86).
  gap_days = 203 > 21 → long-lag branch.
  analogue_date = 2024-11-16 - 364 days = 2023-11-18.
  Closest observation is 2023-11-18 with value 72.
  Prediction = 72.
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


def find_closest_within(series, target_date, max_offset_days=7):
    """
    Find the value in series closest to target_date.
    Returns (value, date) if within max_offset_days, else (None, None).
    """
    if len(series) == 0:
        return None, None
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        obs_date = series.index[idx]
        if abs((obs_date - target_date).days) <= max_offset_days:
            return float(series.iloc[idx]), obs_date
    return None, None


def compute_trend(series):
    """
    One-step linear extrapolation from the last min(4, n) observations.
    Returns trend_pred (clipped to >= 0).
    """
    n = len(series)
    k = min(4, n)
    if k < 2:
        return float(series.iloc[-1])

    y = series.iloc[-k:].values.astype(float)
    x = np.arange(k, dtype=float)

    coeffs = np.polyfit(x, y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # One step beyond last x (which is k-1), so next x = k
    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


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
        persistence = float(series.iloc[-1])

        # Determine gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days > 21:
            # Long-lag branch: pure seasonal analogue (no ratio adjustment)
            analogue_date = target_end_date - pd.Timedelta(days=364)
            val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # Try 365-day analogue as fallback
                analogue_date = target_end_date - pd.Timedelta(days=365)
                val, _ = find_closest_within(series, analogue_date, max_offset_days=7)

            if val is None:
                # No analogue found; fall back to persistence
                prediction = persistence
            else:
                prediction = val
        else:
            # Short-lag branch: 0.6 * trend + 0.4 * persistence
            trend_pred = compute_trend(series)
            prediction = 0.6 * trend_pred + 0.4 * persistence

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