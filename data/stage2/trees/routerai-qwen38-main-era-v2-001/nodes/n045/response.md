

```python
"""Improved seasonal analog forecasting for weekly US influenza hospital admissions.

Improvements over parent:
1. Tighter proximity weighting (half-life 7 days vs 10) for sharper analog focus
2. Stronger recency decay (0.55/year vs 0.70) to prioritize most recent year's pattern
3. Smaller analog window (21 days vs 28) to reduce contamination from off-season data
4. Smooth smoothstep blend between recent-data and seasonal-analog methods for
   intermediate gaps (2-10 weeks) instead of a hard cutoff at 3 weeks
5. Use 365-day year offsets for more accurate seasonal alignment
6. Exponentially-weighted recent prediction for short gaps (more responsive than ES)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def compute_seasonal_analog(dates, values, target_end_date):
    """Pool multi-year seasonal analog observations with proximity and recency weights."""
    all_w = []
    all_v = []

    for days_back in [365, 730, 1095, 1460]:
        analog_date = target_end_date - pd.Timedelta(days=days_back)
        window = pd.Timedelta(days=21)
        mask = (dates >= analog_date - window) & (dates <= analog_date + window)

        if mask.sum() == 0:
            continue

        dist_days = np.abs(
            np.asarray((dates[mask] - analog_date).days, dtype=float)
        )
        # Proximity weight: half-life 7 days (tighter than parent's 10)
        prox_w = np.power(0.5, dist_days / 7.0)
        # Recency weight: decay 0.55 per year (stronger than parent's 0.70)
        recency_w = np.power(0.55, (days_back - 365) / 365.0)

        combined = prox_w * recency_w
        all_w.extend(combined.tolist())
        all_v.extend(values[mask].tolist())

    if all_w:
        all_w_arr = np.array(all_w, dtype=float)
        all_v_arr = np.array(all_v, dtype=float)
        total_w = float(all_w_arr.sum())
        if total_w > 0:
            return float(np.dot(all_v_arr, all_w_arr) / total_w)

    return float(values[-1])


def compute_recent_prediction(values):
    """Exponentially-weighted average of recent observations (most recent weighted heaviest)."""
    lookback = min(len(values), 6)
    recent = values[-lookback:]
    idx = np.arange(len(recent) - 1, -1, -1, dtype=float)
    weights = np.power(0.6, idx)
    return float(np.dot(recent, weights) / weights.sum())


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

    # Compute both candidate predictions
    analog_pred = compute_seasonal_analog(dates, values, target_end_date)
    recent_pred = compute_recent_prediction(values)

    # Blend based on gap size
    if gap_weeks <= 2.0:
        prediction = recent_pred
    elif gap_weeks >= 10.0:
        prediction = analog_pred
    else:
        # Smoothstep interpolation between recent and analog
        t = (gap_weeks - 2.0) / 8.0
        t = float(np.clip(t, 0.0, 1.0))
        t = t * t * (3.0 - 2.0 * t)
        prediction = t * analog_pred + (1.0 - t) * recent_pred

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```