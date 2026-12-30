

```python
"""
52-week analogue primary for long-lag, persistence for short-lag.

Mechanism:
  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21 (short-lag):
     - Use persistence: prediction = last observation value.
  4. If gap_days > 21 (long-lag):
     - Compute target_52w = target_end_date - 364 days.
     - Find the observation in the series closest to target_52w.
     - If found within ±21 days, use that observation's value as the prediction.
     - Otherwise, fall back to multi-year seasonal median (same logic as parent).
     - If no values found in fallback either, use last observation.
  5. Clip to max(0, prediction). If non-finite, set to 0.

Rationale: For long-lag origins, the 52-week-prior observation is the most direct
seasonal analogue for the target date. It reflects the most recent seasonal amplitude,
which is more relevant than an unweighted median across all years that may be diluted
by older seasons with different magnitudes. For short-lag origins, simple persistence
is used as a robust baseline.

Deviation from direction: None. The implementation follows the direction exactly.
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


def long_lag_forecast(series, target_end_date):
    """52-week analogue primary, multi-year seasonal median fallback."""
    # Primary: 52-week analogue
    target_52w = target_end_date - pd.Timedelta(days=364)

    if len(series) > 0:
        idx = series.index.get_indexer([target_52w], method="nearest")[0]
        if idx >= 0:
            obs_date = series.index[idx]
            if abs((obs_date - target_52w).days) <= 21:
                return float(series.iloc[idx])

    # Fallback: multi-year seasonal median (same as parent)
    target_month = target_end_date.month
    target_day = target_end_date.day

    values = []
    for year in sorted(set(series.index.year)):
        try:
            target_in_year = pd.Timestamp(year=year, month=target_month, day=target_day)
        except ValueError:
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
            prediction = float(series.iloc[-1])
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