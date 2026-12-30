

```python
#!/usr/bin/env python3
"""
Direct prior-year seasonal anchor for long-lag Florida influenza forecasts.

Mechanism:
  - If gap (target_end_date - last_observed_date) <= 28 days: use persistence
    (last observed value), because the current season's trajectory is captured
    by recent data.
  - If gap > 28 days:
    1. Compute the prior-year target date: target_end_date - 365 days.
    2. Find the history row with the date closest to that prior-year target.
    3. If the closest date is within 60 days of the prior-year target, use its
       admissions value as the forecast.
    4. Otherwise, fall back to persistence.

Rationale: The parent (n030) applied a season-over-season peak ratio to the
raw seasonal anchor, which degraded performance on the 7 long-lag origins
(MAE 423.38 vs 416.54 for the raw anchor in n014). This implementation
removes the ratio and uses the raw prior-year value directly.

Fallbacks:
  - Fewer than 2 rows: output 0.0.
  - No history date within 60 days of the prior-year target: persistence.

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

        if df.empty or len(df) < 2:
            prediction = 0.0
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Long-lag branch: raw prior-year seasonal anchor
                prior_year_target = target_end_date - pd.Timedelta(days=365)
                distances = (df["date"] - prior_year_target).abs()
                min_dist = distances.min()

                if min_dist <= pd.Timedelta(days=60):
                    # Use the closest date's admissions value
                    candidates = df[distances == min_dist]
                    # Break ties by earlier date
                    best_row = candidates.sort_values("date").iloc[0]
                    prediction = float(best_row["admissions"])
                else:
                    # Fallback to persistence
                    prediction = last_value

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