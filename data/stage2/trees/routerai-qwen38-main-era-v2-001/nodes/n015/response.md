

```python
"""Multi-year weighted seasonal analog with aggregated window-ratio trend.

Improvements over parent (MAE 15808.64):
1. Multi-year seasonal analogs (52, 104, 156 weeks back) with recency-weighted
   blending, leveraging all available history for a more robust seasonal estimate.
2. Aggregated trend via ratio of window sums (4, 8, 12-week windows) instead of
   noisy point-by-point ratios, reducing variance in the year-over-year adjustment.
3. Wider trend clipping [0.6, 1.5] to capture genuine inter-seasonal variation
   that the parent's [0.85, 1.15] would suppress.
4. Smooth gap-dependent blending with controlled transition between recent level
   and seasonal analog, avoiding hard switches.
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

    # === Multi-year seasonal analog ===
    seasonal_preds = []
    seasonal_weights = []

    for k in range(1, 4):
        analog_target = target_end_date - pd.Timedelta(weeks=52 * k)
        window = 14 + 4 * (k - 1)  # 14, 18, 22 days
        mask = (dates >= analog_target - pd.Timedelta(days=window)) & \
               (dates <= analog_target + pd.Timedelta(days=window))

        if mask.sum() >= 1:
            timedeltas = dates[mask] - analog_target
            distances = np.abs(timedeltas.days).astype(float)
            sigma = 10.0 + 3.0 * (k - 1)  # 10, 13, 16
            weights = np.exp(-distances / sigma)
            recency_w = 1.0 / (1.0 + 0.4 * (k - 1))
            seasonal_preds.append(np.average(values[mask], weights=weights))
            seasonal_weights.append(recency_w * weights.sum())

    if seasonal_preds:
        sw = np.array(seasonal_weights, dtype=float)
        sw = sw / sw.sum()
        seasonal_pred = float(np.dot(seasonal_preds, sw))
    else:
        seasonal_pred = float(values[-1])

    # === Aggregated trend estimation via window-sum ratios ===
    trend_factor = 1.0
    trend_estimates = []
    trend_weights = []

    for ws in [4, 8, 12]:
        if n < ws + 2:
            continue
        recent_start = n - ws
        recent_dates = dates[recent_start:n]
        recent_sum = values[recent_start:n].sum()

        center = recent_dates[-1] - pd.Timedelta(weeks=52)
        half_win = pd.Timedelta(days=ws * 3.5)
        prior_mask = (dates >= center - half_win) & (dates <= center + half_win)
        prior_mask = prior_mask & (dates < recent_dates[0] - pd.Timedelta(days=3))

        if prior_mask.sum() >= 2:
            prior_sum = values[prior_mask].sum()
            if prior_sum > 100 and recent_sum > 100:
                ratio = recent_sum / prior_sum
                trend_estimates.append(ratio)
                trend_weights.append(float(ws))

    if trend_estimates:
        te = np.array(trend_estimates)
        tw = np.array(trend_weights)
        te_clipped = np.clip(te, 0.4, 2.5)
        trend_factor = float(np.average(te_clipped, weights=tw))
        trend_factor = float(np.clip(trend_factor, 0.6, 1.5))

    # === Gap-dependent blending ===
    # Exponential smoothing level for short-gap component
    alpha = 0.4
    level = values[-1]
    for i in range(n - 1, max(n - 8, -1), -1):
        level = alpha * values[i] + (1 - alpha) * level

    seasonal_with_trend = seasonal_pred * trend_factor

    # Weight on recent level decays smoothly with gap
    if gap_weeks <= 2.0:
        w_recent = max(0.0, 1.0 - 0.5 * gap_weeks)
    elif gap_weeks <= 4.0:
        w_recent = 0.10
    else:
        w_recent = 0.0

    prediction = w_recent * level + (1.0 - w_recent) * seasonal_with_trend
    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```