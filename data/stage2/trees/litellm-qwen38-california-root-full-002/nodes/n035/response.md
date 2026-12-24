

```python
#!/usr/bin/env python3
"""
Last-observation short lag plus nearest prior-year long lag for weekly
California influenza hospital admissions.

Mechanism:
- Short-lag (gap_days <= 28): forecast = last_admissions (single last observation).
  This preserves the most recent level without dilution from prior weeks.
- Long-lag (gap_days > 28): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  From those, choose the single row with minimum abs(date - analogue_date),
  breaking ties by earlier date. Forecast = that row's admissions.
  If no rows within ±14 days, fall back to median of last 4 observations,
  then single last observation, then 0.
- Clip to max(0, forecast). Ensure finite.

Deviation from parent: The parent used mean of last two observations for
short-lag and mean of all rows within ±14 days for long-lag. This version
uses the single last observation for short-lag and the single nearest
prior-year row for long-lag, which should reduce dilution from adjacent
off-peak weeks while preserving the seasonal fallback.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")

    # Coerce admissions to float and drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    # Keep rows with date <= issue_date when issue_date is present
    if issue_date is not None:
        issue_ts = pd.Timestamp(issue_date)
        df = df[df["date"] <= issue_ts].reset_index(drop=True)

    # If no valid rows remain
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    last_admissions = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: use last observation
        forecast = last_admissions
    else:
        # Long-lag: nearest prior-year analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±14 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask].copy()

        if len(selected) >= 1:
            # Choose the row with minimum abs(date - analogue_date),
            # breaking ties by earlier date
            selected["diff"] = (selected["date"] - analogue_date).abs()
            selected = selected.sort_values(["diff", "date"]).reset_index(drop=True)
            forecast = float(selected["admissions"].iloc[0])
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```