

```python
#!/usr/bin/env python3
"""
Rebalanced long-lag blend with multi-point seasonal anchor.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use pure persistence (last observed value)
- If lag_days > 28 (long-lag):
    a) Compute target_prior = target_end_date - 364 days
    b) Find all history dates within 28 days of target_prior
    c) If at least one such date exists: anchor = median of their admission values;
       prediction = 0.6 * last_value + 0.4 * anchor
    d) Fallback: if no history dates within 28 days of target_prior, use pure persistence

Applicability: For the 7 origins with 161-203-day lags, the last observed value
is from a different season (spring) and is a poor level predictor for a fall target.
Increasing the anchor weight from 0.25 to 0.4 and using the median of all prior-year
points within 28 days (rather than a single nearest point) should reduce anchor noise
and better reflect the seasonal level.

Deviation: None from the selected direction.
"""

import json
import os
import math
import numpy as np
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
                # Short-lag regime: pure persistence
                prediction = last_value
            else:
                # Long-lag regime: multi-point seasonal anchor
                target_prior = target_end_date - timedelta(days=364)

                # Find all history dates within 28 days of target_prior
                date_diffs = (df["date"] - target_prior).abs()
                mask = date_diffs <= timedelta(days=28)
                candidate_values = df.loc[mask, "admissions"].values

                if len(candidate_values) >= 1:
                    anchor = float(np.median(candidate_values))
                    if math.isfinite(anchor):
                        prediction = 0.6 * last_value + 0.4 * anchor
                    else:
                        prediction = last_value
                else:
                    # No history dates within 28 days of target_prior; fallback to persistence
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