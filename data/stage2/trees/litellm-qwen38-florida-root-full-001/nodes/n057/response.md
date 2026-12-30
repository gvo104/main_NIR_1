

```python
"""
Robust persistence via 3-week median for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute robust_persistence: the median of the last min(3, n_rows) observed
   admissions values. This protects against single-week spikes common during
   flu season onset and offset.
3. Compute the annual analogue: the admissions value at the calendar position
   one year (364 days) before target_end_date, preserving day-of-week.
4. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * robust_persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.1 * robust_persistence + 0.9 * analogue

Applicability: In short-lag regimes (14-day lag), the last observation is a strong
predictor but may reflect a transient spike. Using the 3-week median retains the
level signal while reducing noise from single-week anomalies. In long-lag regimes
(up to 203 days), the last observation is from a different season and carries
almost no information; the seasonal analogue dominates.

Deviation from parent: Replaced single-point persistence (last observation) with
the median of the last 3 observations to reduce sensitivity to weekly spikes.

Fallbacks:
- If no row within 21 days of analogue_date exists, use robust_persistence alone.
- If len(df) < 2, use 0.0.
- If prediction is not finite or negative, clip to 0.0.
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

    # Step 1: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 2: Robust persistence - median of last min(3, n_rows) values
    n_robust = min(3, n_rows)
    recent_values = df["admissions"].iloc[-n_robust:].values
    robust_persistence = float(np.median(recent_values))

    # Step 3: Annual analogue (target_end_date - 364 days, preserving day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row in history with date closest to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    min_diff_idx = int(date_diffs.idxmin())
    min_diff_days = date_diffs.iloc[min_diff_idx].days
    analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Fallback: if no row within 21 days of analogue_date, use robust_persistence
    if min_diff_days > 21:
        prediction = robust_persistence
    else:
        # Step 4: Blend based on lag
        if lag_days <= 28:
            prediction = 0.7 * robust_persistence + 0.3 * analogue_value
        else:
            prediction = 0.1 * robust_persistence + 0.9 * analogue_value

    # Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, robust_persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```