

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue: the admissions value at the calendar position
   one year (364 days) before target_end_date, preserving day-of-week.
4. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.1 * persistence + 0.9 * analogue

Applicability: In short-lag regimes (14-day lag), the last observation is a strong
predictor of the next week's value, and the annual analogue introduces noise from
year-to-year variation. In long-lag regimes (up to 203 days), the last observation
is from a completely different season (e.g., spring tail of flu season) and carries
almost no information about the target period (e.g., peak flu season in Nov-Dec).
Reducing its weight to 0.1 lets the seasonal analogue dominate.

Fallbacks:
- If no row within 21 days of analogue_date exists, use persistence.
- If len(df) < 2, use 0.0.
- If prediction is not finite or negative, clip to 0.0.

Deviation from parent: Changed long-lag blend weights from 0.3/0.7 to 0.1/0.9
to reduce the downward bias from stale spring observations when targeting peak
flu season.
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

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 4: Annual analogue (target_end_date - 364 days, preserving day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row in history with date closest to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    min_diff_idx = int(date_diffs.idxmin())
    min_diff_days = date_diffs.iloc[min_diff_idx].days
    analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Fallback: if no row within 21 days of analogue_date, use persistence
    if min_diff_days > 21:
        prediction = persistence
    else:
        # Step 5: Blend based on lag
        if lag_days <= 28:
            prediction = 0.7 * persistence + 0.3 * analogue_value
        else:
            prediction = 0.1 * persistence + 0.9 * analogue_value

    # Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```