

```python
"""
Lag-adaptive persistence-seasonal blend for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute persistence = last observation in the series.
  2. Compute seasonal_naive using the 52-week analogue with multiplicative level adjustment:
     - Find the observation closest to (target_end_date - 364 days); call its value A.
     - recent_mean = mean of the last 4 observations.
     - base_mean = mean of up to 4 observations ending at the analogue date.
     - ratio = recent_mean / base_mean (clipped to [0.1, 10]).
     - seasonal_naive = A * ratio.
  3. Compute gap_days = (target_end_date - last_observation_date).days.
  4. If gap_days <= 21: prediction = 0.85 * persistence + 0.15 * seasonal_naive.
     If gap_days > 21: prediction = 0.30 * persistence + 0.70 * seasonal_naive.
  5. Clip to max(0, prediction).

Rationale: The persistence baseline (MAE 275) far outperforms the seasonal naive parent
(MAE 427) because for the 28 short-lag origins the last observation is a strong predictor.
Blending with weights conditioned on the data gap recovers most of persistence's advantage
on short-lag origins while retaining seasonal information where the last observation is
4-6 months stale.

Fallbacks:
  - If series is empty, prediction = 0.
  - If seasonal_naive is non-finite, set it to persistence before blending.
  - If base_mean is 0 or fewer than 2 base observations, ratio = 1.0.
  - If the 52-week analogue is not within ±7 days, fall back to annual analogue.
  - If fewer than 52 observations, use the annual analogue directly.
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


def compute_seasonal_naive(series, target_end_date):
    """Compute the seasonal naive forecast using 52-week analogue with multiplicative ratio."""
    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        analogue_date = target_end_date - pd.Timedelta(days=365)
        val, _ = find_closest(series, analogue_date)
        return val if val is not None else 0.0

    # Main mechanism: 52-week analogue with multiplicative level adjustment
    analogue_date = target_end_date - pd.Timedelta(days=364)
    A, idx_a = find_closest(series, analogue_date)

    # Check if the closest observation is within ±7 days of analogue_date
    if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
        # Fall back to annual analogue (target - 365 days)
        analogue_date = target_end_date - pd.Timedelta(days=365)
        A, idx_a = find_closest(series, analogue_date)

    if A is None:
        return 0.0

    # recent_mean = mean of the last 4 observations
    n_recent = min(4, len(series))
    recent_mean = float(series.iloc[-n_recent:].mean())

    # base_mean = mean of up to 4 observations ending at idx_a
    start_idx = max(0, idx_a - 3)
    base_values = series.iloc[start_idx:idx_a + 1]

    if len(base_values) < 2 or float(base_values.mean()) == 0.0:
        ratio = 1.0
    else:
        base_mean = float(base_values.mean())
        ratio = recent_mean / base_mean
        # Clip ratio for robustness against extreme values
        ratio = float(np.clip(ratio, 0.1, 10.0))

    return A * ratio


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
        # Persistence: last observation in the series
        persistence = float(series.iloc[-1])

        # Seasonal naive using the parent's mechanism
        seasonal_naive = compute_seasonal_naive(series, target_end_date)

        # If seasonal_naive is non-finite, set it to persistence before blending
        if not np.isfinite(seasonal_naive):
            seasonal_naive = persistence

        # Compute gap in days between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        # Blend based on gap
        if gap_days <= 21:
            prediction = 0.85 * persistence + 0.15 * seasonal_naive
        else:
            prediction = 0.30 * persistence + 0.70 * seasonal_naive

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