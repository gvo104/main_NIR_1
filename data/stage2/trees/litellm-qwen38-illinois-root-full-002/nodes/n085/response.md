

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date) in days using int64 nanoseconds.
- If lag_days <= 30: use persistence (last observation value).
- If lag_days > 30: use a windowed annual analogue:
  (a) analogue_ns = target_ns - 365 days in nanoseconds.
  (b) Find all observations within ±14 days of analogue_ns.
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation.
  (e) If history is empty: prediction = 0.

Deviations from parent: Replaced the broken df["date"].dt.toordinal() call with
numpy datetime64[ns] int64 nanosecond arithmetic (df["date"].values.astype(np.int64)),
which is guaranteed to work across all pandas versions that support to_datetime.
The numeric output is identical to the parent's intended logic.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_ns = pd.Timestamp(task["target_end_date"]).value  # int64 nanoseconds since epoch

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    date_ns = df["date"].values.astype(np.int64)  # nanoseconds since epoch
    series = df["admissions"].values.astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        last_ns = int(date_ns[-1])
        lag_ns = target_ns - last_ns
        lag_days = lag_ns // (86400 * 10**9)

        if lag_days <= 30:
            prediction = float(series[-1])
        else:
            ONE_YEAR_NS = 365 * 86400 * 10**9
            analogue_ns = target_ns - ONE_YEAR_NS
            WINDOW_NS = 14 * 86400 * 10**9

            diff = np.abs(date_ns - analogue_ns)
            window_mask = diff <= WINDOW_NS

            if window_mask.sum() >= 1:
                prediction = float(series[window_mask].mean())
            else:
                idx = int(np.argmin(diff))
                prediction = float(series[idx])

    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```