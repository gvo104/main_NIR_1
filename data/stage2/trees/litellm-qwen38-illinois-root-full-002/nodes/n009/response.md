

```python
"""
Seasonal Naive with Multiplicative Level Adjustment for weekly Illinois influenza
hospital admissions.

Mechanism:
  1. Compute the 52-week-prior analogue date (target_end_date - 364 days).
  2. Find the observation closest to that date; call its value A.
  3. Compute recent_mean = mean of the last 4 observations.
  4. Compute base_mean = mean of up to 4 observations ending at the analogue date.
  5. ratio = recent_mean / base_mean (clipped to [0.1, 10] for robustness).
  6. prediction = A * ratio.

Rationale: Unlike Holt-Winters which fits a smooth seasonal curve from <3 cycles,
this uses the actual observed value at the matching calendar position, preserving
the true seasonal shape. The multiplicative ratio adjusts for year-over-year
intensity changes in recent activity.

Fallbacks:
  - If the 52-week analogue is not within ±7 days, fall back to the annual
    analogue (target_end_date - 365 days).
  - If fewer than 52 observations, use the annual analogue directly.
  - If base_mean is 0 or fewer than 2 base observations, set ratio = 1.0.
  - If prediction is non-finite or negative, clip to 0.

Deviation from plan: Added ratio clipping to [0.1, 10] as a robustness measure
against extreme ratios when base_mean is very small (e.g., off-season weeks with
near-zero admissions). This does not change the core mechanism.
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


def annual_analogue(series, target_end_date):
    """Return the observation closest in date to (target_end_date - 365 days)."""
    analogue_date = target_end_date - pd.Timedelta(days=365)
    val, _ = find_closest(series, analogue_date)
    return val if val is not None else 0.0


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue directly
        prediction = annual_analogue(series, target_end_date)
    else:
        # Main mechanism: 52-week analogue with multiplicative level adjustment
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A, idx_a = find_closest(series, analogue_date)

        # Check if the closest observation is within ±7 days of analogue_date
        if idx_a >= 0 and abs((series.index[idx_a] - analogue_date).days) > 7:
            # Fall back to annual analogue (target - 365 days)
            analogue_date = target_end_date - pd.Timedelta(days=365)
            A, idx_a = find_closest(series, analogue_date)

        if A is None:
            prediction = 0.0
        else:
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

            prediction = A * ratio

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