

```python
"""Damped seasonal nudge anchored to last observation for influenza hospital admissions.
Uses persistence (last observation) as the base forecast and applies a 20% damped
multiplicative seasonal adjustment based on the median seasonal ratio for the target
ISO week. This preserves the strong persistence signal while allowing a gentle seasonal
correction, avoiding the large errors from pure seasonal projection in the parent."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso = target_end.isocalendar()
    target_iso_week = int(target_iso.week)

    base = float(history["admissions"].iloc[-1])

    # Compute ISO year and week for all history rows
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    # For each ISO year, compute annual mean
    year_means = {}
    for y in np.unique(hist_iso_year):
        mask = hist_iso_year == y
        year_means[int(y)] = admissions[mask].mean()

    # Compute seasonal_ratio for each observation (admissions / annual_mean)
    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    # Find observations matching target ISO week number
    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        # Use median for robustness
        robust_ratio = float(np.median(seasonal_ratios[same_week_indices]))
    else:
        # Fallback: closest ISO week by circular distance mod 52
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        robust_ratio = float(seasonal_ratios[closest_idx])

    # Apply damped adjustment: 20% of the seasonal deviation from 1.0
    forecast_val = base * (1.0 + 0.2 * (robust_ratio - 1.0))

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