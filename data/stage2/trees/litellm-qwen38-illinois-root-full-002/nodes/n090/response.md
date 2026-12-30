

```python
"""
Seasonal-ratio short-lag forecast for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Load history.csv and task.json. Compute gap_days = (target_end_date - last_obs_date).days.
  2. If gap_days <= 21 (short-lag branch):
     a. target_analogue_date = target_end_date - 364 days. Find closest observation within ±7 days → target_analogue_val.
     b. recent_analogue_date = last_obs_date - 364 days. Find closest observation within ±7 days → recent_analogue_val.
     c. If recent_analogue_val > 0: ratio = last_obs_val / recent_analogue_val. Else: ratio = 1.0.
     d. If target_analogue_val is found: prediction = target_analogue_val * ratio.
     e. Fallback (target_analogue not found): use parent's 0.6*trend + 0.4*persistence.
  3. If gap_days > 21 (long-lag branch): keep parent's raw 52-week analogue logic unchanged.
  4. Clip to max(0, prediction); ensure finite. Write to ./working/prediction.json.

Rationale:
  During flu season ramp-up, 4-point linear trend extrapolation underestimates
  because weekly growth is super-linear (accelerating). A seasonal-ratio method—
  last year's target-position value scaled by the current-to-last-year intensity
  ratio at the most recent observation—captures both the seasonal shape and
  current intensity, yielding a higher and more accurate forecast when the
  season is ramping.

Control check:
  target_end_date = 2024-11-23, last_obs = 2024-11-09 (34).
  gap_days = 14 <= 21 → short-lag branch.
  target_analogue_date = 2024-11-23 - 364 = 2023-11-25 → value 102.
  recent_analogue_date = 2024-11-09 - 364 = 2023-11-11 → value 54.
  ratio = 34/54 ≈ 0.6296.
  prediction = 102 * 0.6296 ≈ 64.22.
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
        last_obs_date = series.index[-1]
        last_obs_val = float(series.iloc[-1])

        # Determine gap in days between last observation and target
        gap_days = (target_end_date - last_obs_date).days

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
            # Short-lag branch: seasonal-ratio method
            # Step a: Find target analogue (last year at target position)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            target_analogue_val, _ = find_closest_within(
                series, target_analogue_date, max_offset_days=7
            )

            if target_analogue_val is None:
                # Fallback: parent's 0.6*trend + 0.4*persistence
                trend_pred = compute_trend(series)
                prediction = 0.6 * trend_pred + 0.4 * persistence
            else:
                # Step b: Find recent analogue (last year at last-obs position)
                recent_analogue_date = last_obs_date - pd.Timedelta(days=364)
                recent_analogue_val, _ = find_closest_within(
                    series, recent_analogue_date, max_offset_days=7
                )

                # Step c: Compute intensity ratio
                if recent_analogue_val is not None and recent_analogue_val > 0:
                    ratio = last_obs_val / recent_analogue_val
                else:
                    ratio = 1.0

                # Step d: prediction = target_analogue_val * ratio
                prediction = target_analogue_val * ratio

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