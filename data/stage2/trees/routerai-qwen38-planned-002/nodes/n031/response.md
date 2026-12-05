

```python
"""Gap-adaptive switch between persistence and seasonal naive.

When the calendar gap between the last observation and target_end_date is
small (<=14 days), persistence is optimal because the last value is from the
same flu-season phase. When the gap exceeds 14 days, the last observation
comes from a different seasonal phase and is systematically biased; in that
regime the observation nearest to 52 weeks before target provides a better
anchor. Switching on gap size captures the benefit of each method in its
respective regime, lowering overall MAE versus either method alone.
"""
import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    last_date = dates[-1]
    last_value = values[-1]
    gap_days = (target_end - last_date).days

    if gap_days <= 14:
        # Persistence: last observation is from the same seasonal phase
        prediction = last_value
    else:
        # Large gap: find observation nearest to 52 weeks before target
        anchor_date = target_end - pd.Timedelta(days=364)
        # Find the row whose date is closest to anchor_date
        diffs = np.abs((dates - anchor_date).days)
        best_idx = int(np.argmin(diffs))
        best_diff = diffs[best_idx]

        if best_diff <= 21:
            prediction = values[best_idx]
        else:
            # No row within 21 days of anchor; fall back to persistence
            prediction = last_value

    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```