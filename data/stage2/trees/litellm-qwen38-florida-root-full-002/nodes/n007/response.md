

```python
#!/usr/bin/env python3
"""
Lag-regime hybrid forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use persistence (last observed value)
- If lag_days > 28: find the nearest history date to (target_end_date - 365 days);
  if that date is within 28 days of the prior-year anchor, use its admissions;
  otherwise fallback to last_value.

Applicability: Preserves short-lag accuracy via persistence while reducing
repeated-stale-forecast error on long lags by anchoring to the prior-year
seasonal value. The 28-day threshold separates the regime where the last
observation is still recent from the regime where it is months stale.

Deviation: None from the selected direction.
"""

import json
import os
import math
import pandas as pd
from datetime import datetime, timedelta


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    if os.path.exists(history_path):
        df = pd.read_csv(history_path, parse_dates=["date"])
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Sort by date and retain only finite nonnegative admissions
        df = df.sort_values("date").reset_index(drop=True)
        df = df[
            df["admissions"].apply(
                lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
            )
        ].reset_index(drop=True)

        if df.empty:
            prediction = 0.0
        else:
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            lag_days = (target_end_date - last_date).days

            if lag_days <= 28:
                # Short-lag regime: persistence
                prediction = last_value
            else:
                # Long-lag regime: seasonal prior-year anchor
                target_prior = target_end_date - timedelta(days=365)

                # Compute absolute timedelta from each history date to target_prior
                date_diffs = (df["date"] - target_prior).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=28):
                    # Nearest prior-year observation is close enough
                    closest_idx = date_diffs.idxmin()
                    prediction = float(df["admissions"].iloc[closest_idx])
                else:
                    # No suitable prior-year anchor; fallback to persistence
                    prediction = last_value

        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```