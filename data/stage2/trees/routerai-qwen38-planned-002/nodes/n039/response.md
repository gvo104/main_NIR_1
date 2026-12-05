

```python
"""Gap-thresholded persistence with Fourier seasonal fallback.

When the last observation is within 14 days of target_end_date, pure
persistence is used. For larger gaps, a 3-harmonic Fourier model fitted
to all available data provides a seasonally-informed estimate. For
intermediate gaps (14-42 days), a 50/50 blend is used. For gaps > 42
days, the Fourier prediction dominates. This combines the strength of
persistence (MAE 6333) for recent data with seasonal structure (MAE 7357)
for stale data, expected to outperform the parent (MAE 8971).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0

    last_obs = float(values[-1])
    gap = (target_end - dates[-1]).days

    if gap <= 14:
        return max(0.0, last_obs)

    # Fourier model: 3 harmonics + intercept
    t = (dates - dates[0]).days / 364.4
    t_target = (target_end - dates[0]).days / 364.4

    A = np.ones((n, 7))
    for k in range(1, 4):
        A[:, 1 + 2 * (k - 1)] = np.sin(2 * np.pi * k * t)
        A[:, 2 + 2 * (k - 1)] = np.cos(2 * np.pi * k * t)

    coeffs, _, _, _ = np.linalg.lstsq(A, values, rcond=None)

    row = np.ones(7)
    for k in range(1, 4):
        row[1 + 2 * (k - 1)] = np.sin(2 * np.pi * k * t_target)
        row[2 + 2 * (k - 1)] = np.cos(2 * np.pi * k * t_target)

    fourier_pred = float(row @ coeffs)

    if gap <= 42:
        prediction = 0.5 * fourier_pred + 0.5 * last_obs
    else:
        prediction = fourier_pred

    upper = float(np.max(values)) * 1.5
    prediction = max(0.0, min(prediction, upper))

    if not np.isfinite(prediction):
        return 0.0

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```