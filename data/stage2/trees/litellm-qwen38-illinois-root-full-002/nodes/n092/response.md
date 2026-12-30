

```python
"""
Three-way blend with seasonal anchor for short-lag origins and raw seasonal
analogue for long-lag origins for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days <= 21 (short-lag): compute three components:
     (a) trend_pred = OLS one-step extrapolation from last min(4, n) observations, clipped to >= 0;
     (b) persistence = last observed value;
     (c) seasonal_naive = 52-week analogue with multiplicative ratio adjustment (recent_mean / base_mean, clipped [0.1, 10]).
     prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive.
  4. If gap_days > 21 (long-lag): compute two components:
     (a) trend_pred = OLS one-step extrapolation from last min(4, n) observations, clipped to >= 0;
     (b) seasonal_naive = raw 52-week analogue value (NO ratio adjustment).
         The analogue is found at target_end_date - 364 days (or -365 if not within 14 days).
         To reduce single-point noise, average with up to 1 nearest observation on each side within 7 days.
         If no analogue within 14 days of target-364 or target-365, fall back to persistence.
         If series has < 52 rows, use persistence directly.
     prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
  5. Fallbacks: if n < 2, trend_pred = persistence. If any component is non-finite, replace with persistence. Clip final to max(0, value).

Rationale:
  The multiplicative ratio adjustment compares peak-season values (March-April, ~150-200) to
  onset-season values (November, ~50-100), producing a ratio of ~2-3 that inflates the seasonal
  analogue to an unrealistic level. For long-lag origins (gap > 21 days), the recent observations
  are from peak season while the target is in onset season, so the ratio is severely misleading.
  Using the raw analogue value avoids this distortion.

Deviation from plan: None. The implementation follows the direction instructions exactly.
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


def find_closest(series, target_date, max_days=7):
    """Find the value and positional index in series closest to target_date within max_days."""
    if len(series) == 0:
        return None, -1
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        date_diff = abs((series.index[idx] - target_date).days)
        if date_diff <= max_days:
            return float(series.iloc[idx]), idx
    return None, -1


def find_closest_unbounded(series, target_date):
    """Find the value and positional index in series closest to target_date (no max_days restriction)."""
    if len(series) == 0:
        return None, -1
    idx = series.index.get_indexer([target_date], method="nearest")[0]
    if idx >= 0:
        return float(series.iloc[idx]), idx
    return None, -1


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

    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


def compute_seasonal_naive_short(series, target_end_date):
    """
    Seasonal naive with multiplicative level adjustment for short-lag origins.
    Uses 52-week analogue (target - 364 days) with ratio adjustment.
    Falls back to target - 365 days if no close match within 7 days.
    """
    if len(series) < 52:
        analogue_date = target_end_date - pd.Timedelta(days=365)
        val, _ = find_closest_unbounded(series, analogue_date)
        if val is None:
            return float(series.iloc[-1])
        return max(0.0, val)

    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date, max_days=7)

    if A is None:
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date, max_days=7)

    if A is None:
        return float(series.iloc[-1])

    n_recent = min(4, len(series))
    recent_mean = float(series.iloc[-n_recent:].mean())

    start_idx = max(0, idx_a - 3)
    base_values = series.iloc[start_idx: idx_a + 1]

    if len(base_values) < 2 or float(base_values.mean()) == 0.0:
        ratio = 1.0
    else:
        base_mean = float(base_values.mean())
        ratio = recent_mean / base_mean
        ratio = float(np.clip(ratio, 0.1, 10.0))

    prediction = A * ratio
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(series.iloc[-1])

    return prediction


def compute_seasonal_naive_long(series, target_end_date):
    """
    Raw seasonal analogue for long-lag origins (no ratio adjustment).
    Finds the 52-week analogue and averages with up to 1 nearest observation
    on each side within 7 days to reduce single-point noise.
    """
    if len(series) < 52:
        return float(series.iloc[-1])

    # Try target - 364 days first
    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date, max_days=14)

    if A is None:
        # Fall back to target - 365 days
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date, max_days=14)

    if A is None:
        return float(series.iloc[-1])

    # Average with nearest 1 observation on each side within 7 days
    values = [A]

    # Look for nearest observation before idx_a within 7 days
    for i in range(idx_a - 1, max(-1, idx_a - 8), -1):
        if i >= 0:
            date_diff = (series.index[idx_a] - series.index[i]).days
            if date_diff <= 7:
                values.append(float(series.iloc[i]))
                break

    # Look for nearest observation after idx_a within 7 days
    for i in range(idx_a + 1, min(len(series), idx_a + 8)):
        if i < len(series):
            date_diff = (series.index[i] - series.index[idx_a]).days
            if date_diff <= 7:
                values.append(float(series.iloc[i]))
                break

    prediction = float(np.mean(values))
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = float(series.iloc[-1])

    return prediction


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        persistence = float(series.iloc[-1])
        trend_pred = compute_trend(series)

        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            seasonal_naive = compute_seasonal_naive_short(series, target_end_date)
            prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive
        else:
            seasonal_naive = compute_seasonal_naive_long(series, target_end_date)
            prediction = 0.5 * trend_pred + 0.5 * seasonal_naive

    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```