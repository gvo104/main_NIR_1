

```python
"""Exponentially weighted level with damped short-term trend for influenza forecasting.
Estimates current level via exponential weighting (half-life 4 weeks), captures recent
directional movement via linear trend over the last 8 observations, and damps the trend
exponentially (0.7^gap_weeks) to prevent over-extrapolation over large publication gaps.
Blends with last observation for small gaps (<1 week). Avoids the seasonal ratio
instability that hurt the parent (MAE 9182 vs persistence 6332)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    n = len(x)

    # Exponentially weighted level (half-life 4 weeks)
    idx = np.arange(n)
    weights = 0.5 ** ((n - 1 - idx) / 4.0)
    level = float(np.sum(weights * x) / np.sum(weights))

    # Short-term trend: slope over last min(8, n) observations
    if n >= 5:
        m = min(8, n)
        slope = float(np.polyfit(np.arange(m), x[-m:], 1)[0])
    else:
        slope = 0.0

    # Damp the trend to prevent runaway extrapolation over large gaps
    effective_trend = slope * (0.7 ** gap_weeks)

    # Base forecast: level projected forward with damped trend
    base_forecast = level + effective_trend * gap_weeks

    # Blend with last observation for very small gaps
    last_obs = float(x[-1])
    if gap_weeks < 1.0:
        prediction = 0.7 * last_obs + 0.3 * base_forecast
    else:
        prediction = base_forecast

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