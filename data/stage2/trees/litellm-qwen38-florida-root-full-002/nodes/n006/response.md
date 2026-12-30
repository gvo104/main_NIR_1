

```python
#!/usr/bin/env python3
"""
Nearest prior-year weekly anchor forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the admissions value from the history date closest to
(target_end_date - 365 days). This exploits the strong annual seasonality in influenza
admissions, making the forecast depend on the target calendar position rather than
the recency of the last observation. This is particularly beneficial for origins
where the last released observation is months stale (long-lag regime, 161-203 days).

Applicability: Most effective when the target falls in a seasonally active period
(October-April for Florida influenza). For short-lag origins, the prior-year value
still provides a strong seasonal anchor aligned to the target week. If no usable
history exists, falls back to 0.

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Compute candidate date: target - 365 days
            candidate = target_end_date - pd.Timedelta(days=365)

            # Find the history date minimizing abs(date - candidate)
            # Break ties by earlier date
            distances = (df["date"] - candidate).abs()
            min_dist = distances.min()
            candidates = df[distances == min_dist]
            # Break ties by earlier date (sort and take first)
            best_row = candidates.sort_values("date").iloc[0]
            prediction = float(best_row["admissions"])

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```