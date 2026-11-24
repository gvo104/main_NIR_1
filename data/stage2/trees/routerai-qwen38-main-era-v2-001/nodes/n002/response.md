

```python
"""Seasonal naive with trend adjustment for weekly US flu hospitalization forecasting.

Improves over the naive last-value parent by using the same-week-last-year
observation as the primary forecast when the data gap exceeds two weeks,
with an adaptive trend ratio to account for year-to-year intensity shifts.
A 3-week smoothed recent value serves as fallback or for small gaps.
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    # Smoothed recent value (up to 3 weeks)
    n_sm = min(3, len(vals))
    smoothed = float(np.mean(vals[-n_sm:]))

    # Seasonal naive: closest observation to target_end_date - 364 days
    target_ly = target_end_date - timedelta(days=364)
    diffs = np.array([abs((d - target_ly).days) for d in dates])
    idx = int(np.argmin(diffs))
    seasonal = float(vals[idx])
    seasonal_gap = float(diffs[idx])

    # Trend adjustment: compare recent weeks to same period last year
    seasonal_adj = seasonal
    if gap_days <= 42 and len(dates) >= 3:
        n_c = min(4, len(dates))
        recent_d = dates[-n_c:]
        recent_v = vals[-n_c:]
        corr = []
        for rd in recent_d:
            rd_ly = rd - timedelta(days=364)
            dd = np.array([abs((d - rd_ly).days) for d in dates])
            ci = int(np.argmin(dd))
            if dd[ci] <= 7:
                corr.append(float(vals[ci]))
        if len(corr) == n_c and float(np.median(corr)) > 20:
            ratio = float(np.median(recent_v) / np.median(corr))
            seasonal_adj = seasonal * float(np.clip(ratio, 0.5, 2.0))

    # Final prediction logic
    if gap_days <= 14:
        # Recent data available; use smoothed last value
        pred = smoothed
    elif seasonal_gap <= 7:
        # Good seasonal match; use (adjusted) seasonal naive
        pred = seasonal_adj
    else:
        # No good seasonal match; fall back to smoothed recent value
        pred = smoothed

    pred = max(0.0, pred)
    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```