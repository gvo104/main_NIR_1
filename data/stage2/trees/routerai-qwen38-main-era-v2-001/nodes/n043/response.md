

```python
"""Improved seasonal-analog forecast with recent-level blending and enhanced trend correction.

Key improvements over parent:
1. Blends multi-year seasonal analog with a seasonally-adjusted recent level,
   with blend weights that depend on the gap between last observation and target.
   This makes short-gap forecasts more responsive to current conditions while
   keeping long-gap forecasts anchored to the seasonal pattern.
2. Wider analog window (35 days vs 28) for more robust analog estimation.
3. Softer recency weighting (half-life 1.5 years vs 1 year) to better incorporate
   multiple historical years and reduce sensitivity to a single anomalous year.
4. More observations for trend correction (6 vs 4) with slightly higher weight
   (30% vs 20%) and wider cap [0.70, 1.40] vs [0.75, 1.35].
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_value_near(dates, values, target_date, max_dist_days=14):
    """Find the value closest to target_date within max_dist_days."""
    dist = np.abs(np.asarray((dates - target_date).days, dtype=float))
    min_dist = float(dist.min())
    if min_dist > max_dist_days:
        return None
    idx = int(np.argmin(dist))
    return float(values[idx])


def compute_seasonal_analog(dates, values, target_date, weeks_back,
                            window_days=35, half_life=7.0):
    """Compute weighted seasonal analog at weeks_back before target_date."""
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
    last_val = values[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    # Step 1: Compute multi-year seasonal analog with recency weighting
    analogs = []
    for weeks_back in [52, 104, 156, 208]:
        val = compute_seasonal_analog(dates, values, target_end_date,
                                     weeks_back, window_days=35)
        if val is not None:
            analogs.append((weeks_back, val))

    if analogs:
        # Recency weighting: half-life of 1.5 years (78 weeks)
        recency_weights = []
        for weeks_back, val in analogs:
            w = np.power(0.5, weeks_back / 78.0)
            recency_weights.append(w)

        total_w = sum(recency_weights)
        seasonal_pred = sum(w * v for w, (_, v) in zip(recency_weights, analogs)) / total_w
    else:
        seasonal_pred = last_val

    # Step 2: Compute seasonally-adjusted recent level
    # Project the last observation forward using last year's seasonal shape
    ly_last_date = last_date - pd.Timedelta(weeks=52)
    ly_target_date = target_end_date - pd.Timedelta(weeks=52)

    ly_last_val = find_value_near(dates, values, ly_last_date, max_dist_days=14)
    ly_target_val = find_value_near(dates, values, ly_target_date, max_dist_days=14)

    if (ly_last_val is not None and ly_target_val is not None
            and ly_last_val > 50):
        seasonal_ratio = ly_target_val / ly_last_val
        # Guard against extreme ratios
        seasonal_ratio = float(np.clip(seasonal_ratio, 0.2, 5.0))
        recent_adjusted = last_val * seasonal_ratio
    else:
        recent_adjusted = last_val

    # Step 3: Blend seasonal analog and recent-adjusted level based on gap
    # Short gaps trust recent level more; long gaps trust seasonal pattern more
    if gap_weeks <= 1.0:
        blend_weight = 0.80
    elif gap_weeks <= 2.0:
        blend_weight = 0.50
    elif gap_weeks <= 4.0:
        blend_weight = 0.30
    elif gap_weeks <= 8.0:
        blend_weight = 0.10
    else:
        blend_weight = 0.0

    base_pred = blend_weight * recent_adjusted + (1.0 - blend_weight) * seasonal_pred

    # Step 4: Trend correction using recent observations vs same period last year
    recent_n = min(6, n)
    recent_dates = dates[-recent_n:]
    recent_vals = values[-recent_n:]

    ratios = []
    for i in range(recent_n):
        rd = recent_dates[i]
        rv = recent_vals[i]
        ly_target = rd - pd.Timedelta(weeks=52)

        dist = np.abs(np.asarray((dates - ly_target).days, dtype=float))
        min_dist = float(dist.min())

        if min_dist <= 14:
            idx = int(np.argmin(dist))
            ly_val = values[idx]
            if ly_val > 100:
                ratios.append(rv / ly_val)

    if len(ratios) >= 3:
        ratio = float(np.median(ratios))
        # Damped correction: 30% of the full adjustment
        correction = 1.0 + 0.30 * (ratio - 1.0)
        correction = float(np.clip(correction, 0.70, 1.40))
        prediction = base_pred * correction
    else:
        prediction = base_pred

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```