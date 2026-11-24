

```python
"""Improved seasonal-analog forecast with multi-year recency weighting and trend correction.

Improvements over parent:
1. Uses ALL available analog years (52, 104, 156, 208 weeks) with recency-based
   exponential weighting (half-life 1 year) instead of a fixed 72/28 blend of 2 years.
2. Adds a conservative trend correction: compares recent observations with the same
   calendar period from the previous year, applies a damped median-ratio adjustment
   (20% weight, capped to [0.75, 1.35]).
3. Slightly wider analog window (28 days) for more robust analog estimation.
4. For short gaps, uses more lookback (10 obs) and slightly higher alpha (0.40).
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_analog(dates, values, target_date, weeks_back, window_days=28, half_life=7.0):
    """Compute a weighted seasonal analog at `weeks_back` weeks before target_date."""
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    window = pd.Timedelta(days=window_days)
    mask = (dates >= analog_date - window) & (dates <= analog_date + window)

    if mask.sum() == 0:
        return None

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
        alpha = 0.40
        lookback = min(10, n)
        level = values[-1]
        for i in range(n - 2, max(n - lookback - 1, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: multi-year weighted seasonal analog with trend correction

        # Step 1: Collect analog values from all available years
        analogs = []
        for weeks_back in [52, 104, 156, 208]:
            val = compute_analog(dates, values, target_end_date, weeks_back)
            if val is not None:
                analogs.append((weeks_back, val))

        if not analogs:
            prediction = values[-1]
        else:
            # Recency weighting: half-life of 1 year (52 weeks)
            recency_weights = []
            for weeks_back, val in analogs:
                w = np.power(0.5, weeks_back / 52.0)
                recency_weights.append(w)

            total_w = sum(recency_weights)
            base = sum(w * v for w, (_, v) in zip(recency_weights, analogs)) / total_w

            # Step 2: Conservative trend correction
            # Compare the last few observations with the same calendar period last year
            recent_n = min(4, n)
            recent_dates = dates[-recent_n:]
            recent_vals = values[-recent_n:]

            ratios = []
            for i in range(recent_n):
                rd = recent_dates[i]
                rv = recent_vals[i]
                ly_target = rd - pd.Timedelta(weeks=52)

                dist = np.abs(np.asarray((dates - ly_target).days, dtype=float))
                min_dist = float(dist.min())

                if min_dist <= 10:
                    idx = int(np.argmin(dist))
                    ly_val = values[idx]
                    if ly_val > 100:
                        ratios.append(rv / ly_val)

            if len(ratios) >= 2:
                ratio = float(np.median(ratios))
                # Damped correction: only 20% of the full adjustment
                correction = 1.0 + 0.20 * (ratio - 1.0)
                # Cap to avoid extreme adjustments
                correction = float(np.clip(correction, 0.75, 1.35))
                prediction = base * correction
            else:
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