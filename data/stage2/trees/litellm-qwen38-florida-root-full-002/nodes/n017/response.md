

```python
#!/usr/bin/env python3
"""
Damped prior-year anchor for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28: use persistence (last observed value)
- If lag_days > 28: find the nearest history date to (target_end_date - 364 days);
  if that date is within 14 days, use a damped blend 0.75*last_value + 0.25*anchor;
  otherwise fallback to last_value.

Applicability: For the 7 origins with 161-203-day lags, the raw prior-year
same-week anchor is on average worse than persistence, but it may still carry
seasonal direction. The damped blend reduces large seasonal-anchor errors while
retaining a seasonal pull.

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
                # Long-lag regime: damped prior-year anchor
                target_prior = target_end_date - timedelta(days=364)  # 52 weeks

                # Compute absolute timedelta from each history date to target_prior
                date_diffs = (df["date"] - target_prior).abs()
                min_diff = date_diffs.min()

                if min_diff <= timedelta(days=14):
                    # Nearest prior-year observation is close enough
                    closest_idx = date_diffs.idxmin()
                    anchor = float(df["admissions"].iloc[closest_idx])
                    if math.isfinite(anchor):
                        prediction = 0.75 * last_value + 0.25 * anchor
                    else:
                        prediction = last_value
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