

```python
"""Multiplicative seasonal ratio applied to adaptive recent level for influenza forecasting.
Separates epidemic level from seasonal shape by computing value/year_mean ratios per ISO year,
then projects the current level forward using the seasonal ratio for the target ISO week.
Blends with persistence when the target is near the last observation. Deviation from direction:
adds a smooth intermediate blend for gaps 15-28 days to avoid a discontinuity."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_year, target_iso_week, _ = target_end.isocalendar()
    target_iso_week = int(target_iso_week)
    target_iso_year = int(target_iso_year)

    # Compute gap in days
    last_obs_date = history["date"].iloc[-1]
    gap = (target_end - last_obs_date).days

    # Estimate current level: mean of last min(8, len) observations
    n_level = min(8, len(history))
    level = history["admissions"].iloc[-n_level:].mean()

    # Compute ISO year and week for each history row
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # For each ISO year, compute year_mean
    year_means = {}
    for y in np.unique(hist_iso_year):
        mask = hist_iso_year == y
        year_means[int(y)] = admissions[mask].mean()

    # Compute seasonal_ratio for each observation
    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    # Find observations matching target ISO week number
    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        # Select from most recent ISO year that has a match
        candidate_years = hist_iso_year[same_week_indices]
        most_recent_year = int(candidate_years.max())
        recent_mask = same_week_mask & (hist_iso_year == most_recent_year)
        recent_indices = np.where(recent_mask)[0]
        selected_ratio = float(seasonal_ratios[recent_indices].mean())
    else:
        # Fallback: closest ISO week by circular distance mod 52
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(circular.argmin())
        selected_ratio = float(seasonal_ratios[closest_idx])

    # Seasonal forecast
    seasonal_forecast = level * selected_ratio

    # Blend with persistence based on gap
    last_obs = float(history["admissions"].iloc[-1])
    if gap <= 7:
        w_persist = 0.7
    elif gap <= 14:
        w_persist = 0.5
    elif gap <= 28:
        w_persist = 0.3
    else:
        w_persist = 0.0

    if w_persist > 0.0:
        prediction = w_persist * last_obs + (1.0 - w_persist) * seasonal_forecast
    else:
        prediction = seasonal_forecast

    return max(0.0, float(prediction))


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