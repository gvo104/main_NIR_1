

```python
"""
Three-way blend with seasonal anchor for short-lag origins for weekly Illinois
influenza hospital admissions.

Mechanism:
  1. Load history.csv and task.json.
  2. Compute gap_days = (target_end_date - last_obs_date).days.
  3. If gap_days <= 21: compute three components:
     (a) trend_pred = OLS one-step extrapolation from last min(4, n) observations, clipped to >= 0;
     (b) persistence = last observed value;
     (c) seasonal_naive = 52-week analogue (target_end_date - 364 days) with multiplicative
         ratio adjustment (recent_mean of last 4 obs / base_mean of 4 obs ending at analogue
         index, ratio clipped to [0.1, 10]). If no analogue within ±7 days, fall back to
         target - 365 days. If still not found, seasonal_naive = persistence.
     prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive.
  4. If gap_days > 21: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive (same as parent).
  5. Fallbacks: if n < 2, trend_pred = persistence. If any component is non-finite,
     replace with persistence. Clip final to max(0, value).

Rationale:
  The parent's short-lag blend (0.6*trend + 0.4*persistence) ignores seasonal position.
  Adding the ratio-adjusted 52-week seasonal naive as a third component at 30% weight
  anchors the forecast to the expected seasonal level, reducing error when the 4-point
  trend is noisy or misleading at seasonal turning points (onset or decline).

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


def find_closest(series, target_date):
    """Find the value and positional index in series closest to target_date."""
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

    # OLS linear fit: y = intercept + slope * x
    coeffs = np.polyfit(x, y, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # One step beyond last x (which is k-1), so next x = k
    trend_pred = intercept + slope * k
    trend_pred = max(0.0, float(trend_pred))

    if not np.isfinite(trend_pred):
        trend_pred = float(series.iloc[-1])

    return trend_pred


def compute_seasonal_naive(series, target_end_date):
    """
    Seasonal naive with multiplicative level adjustment.
    Uses 52-week analogue (target - 364 days) with ratio adjustment.
    Falls back to target - 365 days if no close match.
    """
    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        analogue_date = target_end_date - pd.Timedelta(days=365)
        val, _ = find_closest(series, analogue_date)
        if val is None:
            return float(series.iloc[-1])
        return max(0.0, val)

    # Main mechanism: 52-week analogue with multiplicative level adjustment
    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date)

    # Check if the closest observation is within ±7 days of analogue_date
    if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
        # Fall back to annual analogue (target - 365 days)
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date)

    if A is None:
        return float(series.iloc[-1])

    # recent_mean = mean of the last 4 observations
    n_recent = min(4, len(series))
    recent_mean = float(series.iloc[-n_recent:].mean())

    # base_mean = mean of up to 4 observations ending at idx_a
    start_idx = max(0, idx_a - 3)
    base_values = series.iloc[start_idx: idx_a + 1]

    if len(base_values) < 2 or float(base_values.mean()) == 0.0:
        ratio = 1.0
    else:
        base_mean = float(base_values.mean())
        ratio = recent_mean / base_mean
        # Clip ratio for robustness against extreme values
        ratio = float(np.clip(ratio, 0.1, 10.0))

    prediction = A * ratio
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(series.iloc[-1])

    return prediction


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

        # Compute trend
        trend_pred = compute_trend(series)

        # Compute seasonal naive
        seasonal_naive = compute_seasonal_naive(series, target_end_date)

        # Determine gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            # Three-way blend: trend + persistence + seasonal anchor
            prediction = 0.4 * trend_pred + 0.3 * persistence + 0.3 * seasonal_naive
        else:
            # Long-lag: blend trend with seasonal naive
            prediction = 0.5 * trend_pred + 0.5 * seasonal_naive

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