```python
"""Improved influenza forecasting with tight seasonal matching and comprehensive YoY trend.

Key improvements over parent:
1. Tighter seasonal analog window (±7 days vs ±42 days) for precise weekly matching,
   since influenza's weekly pattern within a season is sharp.
2. Comprehensive YoY trend estimated from ALL available year-over-year pairs using
   the median (robust to outliers), rather than only the most recent 10 observations.
3. Simple momentum-based prediction for short gaps instead of exponential smoothing,
   avoiding unnecessary lag when the last observation is very close to the target.
4. Higher weight on the seasonal analog for moderate gaps (0.6–0.95 vs 0.5–0.85),
   reflecting the strong seasonality of influenza admissions.
5. Wider trend clip [0.5, 2.0] to accommodate genuine year-over-year magnitude changes.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def find_seasonal_value(dates, values, target_date, max_days=7):
    """Find weighted average of values near target_date within max_days."""
    dists = np.abs((dates - target_date).days).values
    mask = dists <= max_days
    if not mask.any():
        return None
    idx = np.where(mask)[0]
    w = np.exp(-dists[idx] / 3.0)
    return float(np.average(values[idx], weights=w))


def compute_yoy_trend(dates, values, n):
    """Compute median YoY ratio from all available year-over-year pairs."""
    ratios = []
    for i in range(n):
        prior_date = dates[i] - pd.Timedelta(weeks=52)
        dists = np.abs((dates - prior_date).days).values
        mask = dists <= 7
        if mask.any():
            idx = np.where(mask)[0]
            w = np.exp(-dists[idx] / 3.0)
            prior_val = float(np.average(values[idx], weights=w))
            if prior_val > 50 and values[i] > 50:
                ratios.append(values[i] / prior_val)

    if len(ratios) < 3:
        return None
    return float(np.median(ratios))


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

    target_52w = target_end_date - pd.Timedelta(weeks=52)
    target_104w = target_end_date - pd.Timedelta(weeks=104)

    analog_52 = find_seasonal_value(dates, values, target_52w, max_days=7)
    analog_104 = find_seasonal_value(dates, values, target_104w, max_days=7)

    trend = compute_yoy_trend(dates, values, n)

    if gap_weeks <= 1.5:
        # Short gap: momentum from last two observations
        if n >= 2:
            momentum = (values[-1] - values[-2]) * 0.3
            prediction = values[-1] + momentum
        else:
            prediction = float(values[-1])
    elif analog_52 is not None:
        # Seasonal analog available: use it with trend adjustment
        if trend is not None:
            trend_c = float(np.clip(trend, 0.5, 2.0))
            seasonal_pred = analog_52 * trend_c
        else:
            seasonal_pred = analog_52

        if gap_weeks <= 6.0:
            # Moderate gap: blend seasonal with recent level
            recent_level = float(np.median(values[-min(4, n):]))
            w = 0.6 + 0.07 * (gap_weeks - 1.5)
            w = min(w, 0.95)
            prediction = seasonal_pred * w + recent_level * (1.0 - w)
        else:
            prediction = seasonal_pred
    elif analog_104 is not None:
        if trend is not None:
            trend_c = float(np.clip(trend, 0.5, 2.0))
            prediction = analog_104 * trend_c
        else:
            prediction = analog_104
    else:
        # Fallback: median of recent observations
        prediction = float(np.median(values[-min(12, n):]))

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```