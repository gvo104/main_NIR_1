

```python
"""
Most-recent-year seasonal analogue for stale origins.

Mechanism:
- When gap <= 60 days (short-lag), use spike-capped persistence: the last
  admissions value capped at 2x the median of the last 4 weeks.
- When gap > 60 days (stale), use the most recent prior-year same-week value.
  Iterate k=1,2,3,...; compute anchor = target_end_date - 364*k days; find
  rows within 7 days of anchor. Use the median of admissions from the first k
  that yields at least one match (i.e., the most recent prior year). This
  captures the most current season's intensity rather than diluting it with
  weaker older seasons via a multi-year median.
- If no k yields a match, fall back to the overall median of history.

This is a deviation from the parent's stale branch which collected all prior
years and took the median. The hypothesis is that for stale origins targeting
peak flu season, the single most recent prior-year same-week value is a better
predictor because it captures the most current season's intensity, strain, and
reporting patterns.

Control check trace:
  issue_date=2024-11-06, target_end_date=2024-11-16, latest=2024-04-27
  gap = 203 > 60 -> stale branch
  k=1: anchor = 2024-11-16 - 364 = 2023-11-18
  History contains 2023-11-18 with admissions=360 (within 7 days)
  Forecast = 360. Matches expected.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    if gap <= 60:
        # Short-lag branch: spike-capped persistence
        last_admissions = history["admissions"].iloc[-1]

        # Get last 4 values (or fewer if history has fewer rows, minimum 2)
        n = min(4, len(history))
        n = max(n, 2)
        last_n = history["admissions"].iloc[-n:]
        med4 = float(np.median(last_n))

        if len(history) < 2:
            # Fewer than 2 rows: use last_admissions directly
            if (
                pd.notna(last_admissions)
                and np.isfinite(last_admissions)
                and last_admissions >= 0
            ):
                forecast = float(last_admissions)
            else:
                forecast = 0.0
        elif (
            pd.notna(last_admissions)
            and np.isfinite(last_admissions)
            and last_admissions >= 0
        ):
            if last_admissions > 2.0 * med4:
                forecast = 2.0 * med4
            else:
                forecast = float(last_admissions)
        else:
            # If last_admissions is missing or nonfinite, use med4
            forecast = med4
    else:
        # Stale branch: most-recent-year seasonal analogue
        first_history_date = history["date"].iloc[0]
        forecast = None

        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            anchor_ts = pd.Timestamp(anchor)

            # Stop if anchor is before the first history date (with buffer)
            if anchor_ts < first_history_date - pd.Timedelta(days=7):
                break

            mask = (history["date"] - anchor_ts).abs().dt.days <= 7
            matched = history.loc[mask, "admissions"]

            if len(matched) > 0:
                forecast = float(np.median(matched))
                break

            k += 1

        if forecast is None:
            # Fallback: overall median of history
            forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```