

```python
"""
Fixed 0.6/0.4 seasonal blend for long-lag origins in weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation).
- Long-lag (target_lag_days > 14):
    1. If n_rows < 53, fall back to persistence.
    2. Find the observation closest to target_end_date - 364 days (the annual
       analogue). If the gap exceeds 21 days, fall back to persistence.
    3. Otherwise: prediction = 0.6 * recent_level + 0.4 * analogue_value.
- Safety: if prediction is not finite or negative, use the median of all observations.

Deviation from parent (n023): The parent used an adaptive weight that reduced the
analogue weight from 0.4 to 0.2 when relative_diff >= 0.3. This reverts to the
fixed 0.6/0.4 blend from ancestor n010, which scored 404.93 MAE versus the
parent's 405.23. The adaptive threshold over-corrected on long-lag origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        # Short-lag: use most recent observation (persistence)
        prediction = last_obs_value
    else:
        # Long-lag: fixed 0.6/0.4 seasonal blend
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                # Fallback: no close analogue match
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value

                # Fixed 0.6/0.4 blend (revert from adaptive weight)
                prediction = 0.6 * recent_level + 0.4 * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```