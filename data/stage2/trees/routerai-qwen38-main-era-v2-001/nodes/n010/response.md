

```python
"""Fixed seasonal-analog forecast with exponential decay weighting.

Repairs the parent's bug where TimedeltaIndex.days returned a pandas Index
object instead of a numpy array, causing AttributeError on .sum().
The fix uses np.asarray() to ensure all intermediate computations produce
numpy arrays. Methodology is preserved: exponential smoothing for short gaps,
weighted multi-year seasonal analog for large gaps.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def weighted_analog(
    dates, values, target_date, weeks_back, window_days=21, half_life=7.0
):
    """Compute a weighted seasonal analog at `weeks_back` weeks before target_date."""
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    window = pd.Timedelta(days=window_days)
    mask = (dates >= analog_date - window) & (dates <= analog_date + window)

    if mask.sum() == 0:
        return None

    # Fix: explicitly convert to numpy array to avoid Index object issues
    dist_days = np.abs(np.asarray((dates[mask] - analog_date).days, dtype=float))
    weights = np.power(0.5, dist_days / half_life)
    total_weight = float(weights.sum())

    if total_weight == 0:
        return None

    return float(np.dot(values[mask], weights) / total_weight)


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.35
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: multi-year weighted seasonal analog
        analog_52 = weighted_analog(dates, values, target_end_date, 52)
        analog_104 = weighted_analog(dates, values, target_end_date, 104)

        if analog_52 is not None and analog_104 is not None:
            # Blend two years of analogs to reduce single-season variance
            base = 0.72 * analog_52 + 0.28 * analog_104
        elif analog_52 is not None:
            base = analog_52
        elif analog_104 is not None:
            base = analog_104
        else:
            # Fallback: use last observed value
            base = values[-1]

        prediction = base

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```