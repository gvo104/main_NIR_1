

```python
"""Seasonal naive forecast with local smoothing for weekly US influenza hospital admissions.

Improvement over parent (last-value): exploits strong annual seasonality in flu admissions
by forecasting from the same calendar week in prior years, with weighted local averaging
around the seasonal analog date and a 2-year blend for robustness.
"""

import json
import csv
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def load_inputs():
    with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with Path("input/task.json").open(encoding="utf-8") as f:
        task = json.load(f)
    return history, task


def seasonal_forecast(target_date, dates_np, admissions, lag_days, window_days=10):
    """Return weighted average of observations near (target - lag_days)."""
    seasonal_target = np.datetime64(target_date - timedelta(days=lag_days))
    diffs = np.abs(dates_np - seasonal_target).astype(np.int64)
    mask = diffs <= window_days
    if not mask.any():
        return None
    # Inverse-distance weighting: closer observations get more weight
    weights = 1.0 / (diffs[mask].astype(float) + 1.0)
    return float(np.average(admissions[mask], weights=weights))


def main():
    history, task = load_inputs()
    if not history:
        raise ValueError("history is empty")

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    dates = np.array([datetime.strptime(r["date"], "%Y-%m-%d") for r in history])
    admissions = np.array([float(r["admissions"]) for r in history])
    dates_np = dates.astype("datetime64[D]")

    # Seasonal forecasts from 1 and 2 years ago
    pred_1yr = seasonal_forecast(target_end_date, dates_np, admissions, lag_days=364)
    pred_2yr = seasonal_forecast(target_end_date, dates_np, admissions, lag_days=728)

    if pred_1yr is not None and pred_2yr is not None:
        # Blend: weight recent year more heavily
        prediction = 0.7 * pred_1yr + 0.3 * pred_2yr
    elif pred_1yr is not None:
        prediction = pred_1yr
    elif pred_2yr is not None:
        prediction = pred_2yr
    else:
        # Fallback: last available observation
        prediction = float(admissions[-1])

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


main()
```