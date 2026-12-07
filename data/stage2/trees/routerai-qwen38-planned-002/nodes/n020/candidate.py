"""Gap-adaptive persistence to seasonal naive ensemble.

Blends persistence (last observation) with seasonal naive (observation
closest to target_end minus 364 days) using a weight that increases
with the calendar gap between the last observation and target_end_date.
When the gap is small, persistence dominates; when large, the seasonal
match (in the correct season) receives more weight. This avoids the
unstable multiplicative ratio of the parent while adapting to data
availability.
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

    persistence = float(values[-1])

    # Gap in weeks between last observation and target
    gap_days = (target_end - dates[-1]).days
    gap_weeks = max(0.0, gap_days / 7.0)

    # Seasonal naive: observation closest to target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))

    if diffs_52[idx_52] <= 14:
        seasonal = float(values[idx_52])
        # Weight increases with gap, capped at 0.65
        # At gap=1wk: 0.05, gap=5wk: 0.25, gap=10wk: 0.50, gap>=13wk: 0.65
        seasonal_weight = min(0.65, gap_weeks / 20.0)
        forecast_val = (
            1.0 - seasonal_weight
        ) * persistence + seasonal_weight * seasonal
    else:
        forecast_val = persistence

    return max(0.0, float(forecast_val))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
