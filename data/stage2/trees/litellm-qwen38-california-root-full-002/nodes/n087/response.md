

```python
#!/usr/bin/env python3
"""
Long-Gap Ten-Percent Prior-Year Same-Week Blend for weekly California influenza hospital admissions.

Mechanism:
- Read history sorted by date, take the last observed admissions value.
- Compute gap_days = (target_end_date - last_date).days.
- If gap_days <= 150: use pure persistence (last value).
- If gap_days > 150: attempt to find a prior-year same-week observation.
  - Target prior date = target_end_date - 364 days (exactly 52 weeks).
  - Find the history row closest to that date; accept if within 7 days.
  - If no match within 7 days, try target_end_date - 365 days.
  - On tie (equal distance), choose the earlier date.
  - If a valid prior_value is found: forecast = 0.9 * last_value + 0.1 * prior_value.
  - If no match: fall back to persistence (last_value).
- Clip to nonnegative, ensure finite.

Rationale:
The parent (n042) used a 50/50 seasonal blend for long-gap origins, which
increased MAE from 525.77 to 540.7. This direction tests a much smaller
10% weight on the prior-year value, providing a mild seasonal nudge without
the large error increase seen with 50/50 blending. The 28 short-gap origins
use identical persistence logic as the parent, so any MAE change is
attributable solely to the 7 long-lag origins.

Check trace (control input):
- last_date=2024-04-27, last_value=151
- target_end_date=2024-11-16
- gap_days = 203 > 150
- target_prior_date = 2024-11-16 - 364d = 2023-11-18
- Row 2023-11-18 exists with admissions=360, diff=0d <= 7d
- forecast = 0.9*151 + 0.1*360 = 135.9 + 36.0 = 171.9
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    os.makedirs("./working", exist_ok=True)

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        last_value = float(df["admissions"].iloc[-1])
        last_date = df["date"].iloc[-1]

        if not np.isfinite(last_value):
            last_value = 0.0

        gap_days = (target_end_date - last_date).days

        if gap_days > 150:
            prior_value = None

            for offset in [364, 365]:
                target_prior_date = target_end_date - pd.Timedelta(days=offset)
                diffs = (df["date"] - target_prior_date).abs()
                min_diff = diffs.min()
                if min_diff <= pd.Timedelta(days=7):
                    # Among rows at the minimum distance, choose the earliest date
                    mask = diffs == min_diff
                    tied = df[mask].sort_values("date")
                    prior_value = float(tied["admissions"].iloc[0])
                    break

            if prior_value is not None and np.isfinite(prior_value):
                forecast = 0.9 * last_value + 0.1 * prior_value
            else:
                forecast = last_value
        else:
            forecast = last_value

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```