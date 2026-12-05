

```python
"""Trend-extrapolated base with mild seasonal ratio correction for influenza admissions.
Fits a linear trend on the last up-to-8 observations, projects forward to the target date,
and blends with persistence using a gap-dependent weight to avoid unreliable long-range
extrapolation. A 25%-weighted seasonal ratio adjustment handles seasonal position.
This improves on the parent's pure persistence by capturing short-term epidemic dynamics
(rising/falling) while remaining stable for large observation-to-target gaps."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    last_obs = float(history["admissions"].iloc[-1])
    last_date = history["date"].iloc[-1]

    target_offset_days = (target_end - last_date).days
    target_offset_weeks = target_offset_days / 7.0
    if target_offset_weeks < 0:
        target_offset_days = 0
        target_offset_weeks = 0.0

    # Fit linear trend on last N observations using day offsets from last obs
    N = min(len(history), 8)
    if N >= 2:
        window = history.iloc[-N:]
        dates = window["date"].values
        x = np.array([(d - last_date).days for d in dates], dtype=float)
        y = window["admissions"].values.astype(float)

        if np.std(x) > 1e-10:
            slope, intercept = np.polyfit(x, y, 1)
            trend_forecast = intercept + slope * target_offset_days
        else:
            trend_forecast = last_obs
    else:
        trend_forecast = last_obs

    # Clip negative trend to last observation
    if trend_forecast < 0:
        trend_forecast = last_obs

    # Blend trend with persistence: trust trend more when gap is small
    weight = 1.0 / (1.0 + target_offset_weeks / 4.0)
    blended = weight * trend_forecast + (1.0 - weight) * last_obs

    # Seasonal ratio correction
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    year_means = {}
    for yr in np.unique(hist_iso_year):
        mask = hist_iso_year == yr
        year_means[int(yr)] = admissions[mask].mean()

    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        robust_ratio = float(np.median(seasonal_ratios[same_week_indices]))
    else:
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        robust_ratio = float(seasonal_ratios[closest_idx])

    # Apply mild seasonal correction
    forecast_val = blended * (1.0 + 0.25 * (robust_ratio - 1.0))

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