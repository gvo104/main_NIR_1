

```python
#!/usr/bin/env python3
"""
Short-lag prior-year seasonal blend.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- If lag_days <= 28 (short-lag):
    a) Compute target_prior = target_end_date - 364 days
    b) Find all history dates within 28 days of target_prior
    c) If at least one such date exists: anchor = median of their admission values;
       prediction = 0.85 * last_value + 0.15 * anchor
    d) Fallback: if no prior-year dates within the window, use pure persistence (last_value)
- If lag_days > 28 (long-lag):
    a) Compute target_prior = target_end_date - 364 days
    b) Find all history dates within 28 days of target_prior
    c) If at least one such date exists: anchor = median of their admission values;
       prediction = 0.6 * last_value + 0.4 * anchor
    d) Fallback: if no history dates within 28 days of target_prior, use pure persistence

Applicability: For the 28 short-lag origins, pure persistence discards the prior-year
seasonal level. A small blend (0.85 last / 0.15 prior-year median) should reduce MAE
when the influenza season follows a similar trajectory to the prior year, which is
typical during the ramp-up phase where the level is rising and the prior year provides
a directional reference. The long-lag branch is unchanged from the parent.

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
                # Short-lag regime: prior-year seasonal blend
                target_prior = target_end_date - timedelta(days=364)

                # Find all history dates within 28 days of target_prior
                date_diffs = (df["date"] - target_prior).abs()
                mask = date_diffs <= timedelta(days=28)
                candidate_values = df.loc[mask, "admissions"].values

                if len(candidate_values) >= 1:
                    anchor = float(np.median(candidate_values))
                    if math.isfinite(anchor):
                        prediction = 0.85 * last_value + 0.15 * anchor
                    else:
                        prediction = last_value
                else:
                    # No prior-year dates within the window; fallback to persistence
                    prediction = last_value
            else:
                # Long-lag regime: multi-point seasonal anchor (unchanged from parent)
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