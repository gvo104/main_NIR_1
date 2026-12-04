

```python
"""Seasonal analog forecasting for weekly US influenza hospital admissions.

Fixes the parent's pandas Index vs numpy array bug by ensuring all
intermediate computations use numpy arrays. Adds a 3-year (156-week)
analog for additional robustness when data spans multiple years.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def weighted_analog(dates_np, values_np, target_date, weeks_back,
                    window_days=21, half_life=7.0):
    """Weighted seasonal analog at `weeks_back` weeks before target_date.

    All inputs are numpy arrays to avoid pandas Index attribute errors.
    """
    analog_date = target_date - pd.Timedelta(weeks=weeks_back)
    analog_np = analog_date.to_numpy()
    window_td = np.timedelta64(window_days, "D")

    mask = (dates_np >= analog_np - window_td) & (dates_np <= analog_np + window_td)

    if not mask.any():
        return None

    dist_days = np.abs(
        (dates_np[mask] - analog_np).astype("timedelta64[D]").astype(float)
    )
    weights = np.power(0.5, dist_days / half_life)
    total_weight = weights.sum()

    if total_weight == 0:
        return None

    return float(np.dot(values_np[mask], weights) / total_weight)


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates_np = history["date"].to_numpy()
    values_np = history["admissions"].values.astype(float)
    n = len(values_np)

    last_date = pd.Timestamp(dates_np[-1])
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.35
        level = values_np[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values_np[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: multi-year weighted seasonal analog
        analog_52 = weighted_analog(dates_np, values_np, target_end_date, 52)
        analog_104 = weighted_analog(dates_np, values_np, target_end_date, 104)
        analog_156 = weighted_analog(dates_np, values_np, target_end_date, 156)

        # Collect available analogs with relative weights
        candidates = []
        if analog_52 is not None:
            candidates.append((analog_52, 0.55))
        if analog_104 is not None:
            candidates.append((analog_104, 0.30))
        if analog_156 is not None:
            candidates.append((analog_156, 0.15))

        if candidates:
            total_w = sum(w for _, w in candidates)
            base = sum(v * w for v, w in candidates) / total_w
        else:
            # Fallback: use last observed value
            base = values_np[-1]

        prediction = base

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```