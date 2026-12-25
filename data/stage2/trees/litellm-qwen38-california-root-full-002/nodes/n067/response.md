

```python
#!/usr/bin/env python3
"""
Calendar-horizon median momentum for weekly California influenza hospital
admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days): Compute the median of the last up to three
  week-to-week differences (y[i]-y[i-1] for i=n-3..n-1). Scale by the
  calendar horizon in weeks (h_weeks = max(1, gap_days/7)) and add to the
  last observation with a 0.5 damping factor. The result is clipped to
  [0, last_admissions + 3*max(0, d)] to prevent excessive extrapolation.
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Deviation from instructions: None. The implementation follows the direction
specification exactly.

Applicability: The momentum approach captures short-term directional
movement in the most recent weeks, which is particularly useful when the
flu season is in a rapid rise or decline phase. The 0.5 damping factor and
upper clipping prevent over-extrapolation during volatile periods. This
replaces the parent's WLS seasonal regression for short-lag origins,
hypothesizing that local momentum is a stronger signal than the global
seasonal trend for 14-day horizons.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: median momentum
        n = len(df)
        if n < 2:
            forecast = last_admissions
        else:
            y = df["admissions"].values.astype(float)

            # Compute last up to 3 week-to-week differences
            num_diffs = min(3, n - 1)
            diffs = []
            for i in range(n - 1, n - 1 - num_diffs, -1):
                diffs.append(y[i] - y[i - 1])

            d = float(np.median(diffs))
            if not np.isfinite(d):
                d = 0.0

            h_weeks = max(1.0, gap_days / 7.0)

            forecast = last_admissions + 0.5 * d * h_weeks

            # Cap to [0, last_admissions + 3*max(0.0, d)]
            upper_cap = last_admissions + 3.0 * max(0.0, d)
            forecast = max(0.0, min(forecast, upper_cap))

            if not np.isfinite(forecast):
                forecast = last_admissions
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Final safety: clip to nonnegative and ensure finite
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```