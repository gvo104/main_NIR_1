

```python
"""Weighted seasonal-analog forecast for weekly US influenza hospital admissions.

Improvements over the parent:
1. Wider seasonal analog window (±4 weeks vs ±2 weeks) with exponential decay
   weighting (sigma=14 days) for smoother, more robust seasonal estimates.
2. Conservative multiplicative trend adjustment using the ratio of recent
   observations to their 52-week-prior counterparts, clipped to [0.85, 1.15]
   to avoid over-correction from noisy off-season ratios.
3. Fixed the .abs() bug: TimedeltaIndex.days returns a plain Index, so we
   use np.abs() instead of the pandas Series .abs() method.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: weighted seasonal analog with trend adjustment
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        window_days = 28  # ±4 weeks

        mask = (dates >= target_52w - pd.Timedelta(days=window_days)) & (
            dates <= target_52w + pd.Timedelta(days=window_days)
        )

        if mask.sum() >= 1:
            # FIX: use np.abs() since .days on TimedeltaIndex returns a plain Index
            distances = np.abs((dates[mask] - target_52w).days)
            weights = np.exp(-distances / 14.0)
            seasonal_analog = np.average(values[mask], weights=weights)

            # Conservative trend adjustment via year-over-year ratios
            ratios = []
            ratio_weights = []
            for i in range(n):
                obs_date = dates[i]
                prior_target = obs_date - pd.Timedelta(weeks=52)
                prior_mask = (dates >= prior_target - pd.Timedelta(days=7)) & (
                    dates <= prior_target + pd.Timedelta(days=7)
                )
                if prior_mask.sum() >= 1:
                    prior_val = values[prior_mask].mean()
                    if prior_val > 200 and values[i] > 200:
                        ratio = values[i] / prior_val
                        ratios.append(ratio)
                        mag_weight = min(values[i], prior_val) / 1000.0
                        ratio_weights.append(0.75 ** (n - 1 - i) * mag_weight)

            if len(ratios) >= 4:
                ratios = np.array(ratios)
                ratio_weights = np.array(ratio_weights)
                total_w = ratio_weights.sum()
                if total_w > 0:
                    trend_factor = np.average(ratios, weights=ratio_weights)
                    trend_factor = float(np.clip(trend_factor, 0.85, 1.15))
                    prediction = seasonal_analog * trend_factor
                else:
                    prediction = seasonal_analog
            else:
                prediction = seasonal_analog
        else:
            prediction = values[-1]

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```