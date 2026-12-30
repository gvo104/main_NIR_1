

```python
#!/usr/bin/env python3
"""
Windowed prior-year seasonal anchor for long-lag Florida influenza forecasts.

Mechanism:
  - If gap (target_end_date - last_observed_date) <= 28 days: use persistence
    (last observed value), because the current season's trajectory is captured
    by recent data.
  - If gap > 28 days:
    1. Compute prior_year_target = target_end_date - 365 days.
    2. Select all history rows with dates in [prior_year_target - 14 days,
       prior_year_target + 14 days].
    3. If at least one row exists in the window: prediction = mean of their
       admissions values.
    4. If no rows in window: fall back to the single nearest prior-year value
       (nearest to prior_year_target).
    5. If no prior-year value exists at all (history has no usable rows):
       fall back to persistence.

Rationale: The single nearest prior-year value can be one point in a multi-week
peak. A ±14 day window mean captures the local level better, reducing variance
in long-lag forecasts where the flu peak spans multiple weeks. Unlike the parent
which multiplies by a season-over-season ratio, this approach uses only the
prior-year local level directly, avoiding ratio noise.

Fallbacks:
  - Empty history or missing file: output 0.0.
  - Fewer than 1 row after cleaning: output 0.0.
  - No rows in window: nearest prior-year value.
  - No usable rows at all: persistence (last value).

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
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Long-lag branch: windowed prior-year seasonal anchor
                prior_year_target = target_end_date - pd.Timedelta(days=365)
                window_start = prior_year_target - pd.Timedelta(days=14)
                window_end = prior_year_target + pd.Timedelta(days=14)

                # Select rows in the ±14 day window around prior_year_target
                in_window = df[
                    (df["date"] >= window_start) & (df["date"] <= window_end)
                ]

                if len(in_window) >= 1:
                    # Mean of all values in the window
                    prediction = float(in_window["admissions"].mean())
                else:
                    # Fallback: single nearest prior-year value
                    distances = (df["date"] - prior_year_target).abs()
                    min_dist = distances.min()
                    candidates = df[distances == min_dist]
                    # Break ties by earlier date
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