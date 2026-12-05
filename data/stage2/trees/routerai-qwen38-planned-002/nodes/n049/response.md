

```python
"""Persistence with adaptive multi-week seasonal ratio and gap-aware damping.
Anchors to the last observation and applies a data-adaptive damped seasonal
correction from a wider ±3-week window. The damping is higher when the seasonal
pattern is consistent across years and reduced when the observation-to-target
gap is large, avoiding the over-extrapolation that hurt the parent's trend approach."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    last_obs = float(history["admissions"].iloc[-1])
    last_date = history["date"].iloc[-1]

    gap_weeks = (target_end - last_date).days / 7.0
    if gap_weeks < 0:
        gap_weeks = 0.0

    # Compute ISO year and week for all history rows
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # Compute per-year means
    year_means = {}
    for yr in np.unique(hist_iso_year):
        mask = hist_iso_year == yr
        year_means[int(yr)] = float(admissions[mask].mean())

    # Compute seasonal ratios (admissions / year_mean), guard year_mean > 1
    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    # Build candidate pool: ISO week within ±3 (circular on 52-week cycle)
    diffs = np.abs(hist_iso_week - target_iso_week)
    circular = np.minimum(diffs, 52 - diffs)
    pool_mask = circular <= 3
    pool_indices = np.where(pool_mask)[0]

    if len(pool_indices) == 0:
        # Fallback: single closest week
        closest_idx = int(np.argmin(circular))
        pool_indices = np.array([closest_idx])

    pool_ratios = seasonal_ratios[pool_indices]
    ratio_estimate = float(np.median(pool_ratios))

    # Compute consistency: high when seasonal pattern is stable across years
    if len(pool_indices) >= 2:
        std_ratio = float(np.std(pool_ratios))
    else:
        std_ratio = 0.0
    consistency = 1.0 / (1.0 + std_ratio / (abs(ratio_estimate) + 1e-6))

    # Base alpha scaled by consistency
    base_alpha = 0.25 * consistency

    # Gap penalty: reduce seasonal trust when epidemic may have evolved
    if gap_weeks > 4:
        gap_factor = max(0.5, 1.0 - (gap_weeks - 4) / 20.0)
        base_alpha *= gap_factor

    # Final forecast: persistence with multiplicative seasonal nudge
    forecast_val = last_obs * (1.0 + base_alpha * (ratio_estimate - 1.0))

    return max(0.0, float(forecast_val))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```