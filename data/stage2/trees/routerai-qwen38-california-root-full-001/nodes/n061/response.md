```python
"""
Annual ISO-week median for stale long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Sort by date; filter to date <= issue_date if present.
3. Compute gap_days = (target_end_date - last_observation_date).days.
4. If gap_days <= 28: prediction = last observed admissions (persistence).
5. If gap_days > 28:
   a. target_week = ISO week number of target_end_date.
   b. Find all history rows whose ISO week == target_week.
   c. If any exist: prediction = median of their admissions.
   d. Else, for offset in [1,2,3,4]: find rows with circular week distance <= offset.
      Use median of first nonempty set.
   e. If still empty: median of all admissions.
   f. If no finite values: 0.
6. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent uses a +/-14-day window around target_end_date - 364 days, assuming
the immediately prior year is the best seasonal analogue and discarding the
multi-year weekly season and the exact target ISO week. This implementation
instead uses the exact target ISO week across all available years, producing
a robust, target-week-specific seasonal level. This gives different forecasts
for different long-lag target weeks and leverages multi-year data when available,
directly addressing the repeated-predictions problem of the prior-year-only window.

Deviation from parent: Replaced the prior-year-only +/-14-day window with a
multi-year ISO-week median, which is more robust and target-week-specific.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter by issue_date if present
    if "issue_date" in task:
        issue_date = pd.Timestamp(task["issue_date"])
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Persistence: recent data is fresh enough to use directly
            prediction = last_obs_admissions
        else:
            # Seasonal branch: annual ISO-week median
            target_week = target_end_date.isocalendar()[1]

            # Compute ISO week for each history date
            weeks = df["date"].apply(lambda d: d.isocalendar()[1])

            # Primary: exact ISO week match
            mask_exact = (weeks == target_week)
            if mask_exact.any():
                prediction = float(df.loc[mask_exact, "admissions"].median())
            else:
                # Fallback: circular week distance offsets 1, 2, 3, 4
                prediction = None
                for offset in [1, 2, 3, 4]:
                    diff = (weeks - target_week).abs()
                    circ_diff = np.minimum(diff, 52 - diff)
                    mask_offset = circ_diff <= offset
                    if mask_offset.any():
                        prediction = float(df.loc[mask_offset, "admissions"].median())
                        break

                if prediction is None:
                    # Fallback: median of all admissions
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```