```python
#!/usr/bin/env python3
"""
Prior-Season Window Median for weekly California influenza hospital admissions.

Mechanism: Instead of using the single closest observation 52 weeks (364 days) before
target_end_date, this method uses the median of all released observations within ±14
calendar days of the 52-week analogue date (target_end_date - 364d). This reduces
sensitivity to a single noisy seasonal point when multiple prior-year weeks bracket
the target date.

Fallback chain:
1. Median of rows within ±14 days of (target_end_date - 364d).
2. If empty, median of rows within ±14 days of (target_end_date - 728d).
3. If empty, median of rows in the same calendar month of the prior year.
4. If empty, overall median of all history.
5. If no rows at all, prediction is 0.

No future data is used: all anchor dates are well before issue_date.
No randomness. Deterministic.

Deviation from parent: The parent used the single closest observation within ±7 days.
This direction broadens the window to ±14 days and uses the median of all rows in that
window, which is more robust when multiple prior-season observations are available.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Replace NaN admissions with 0, clip to 0
    df["admissions"] = df["admissions"].fillna(0).clip(lower=0)

    # If no rows, write prediction 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 3: anchor = target_end_date - 364 days; window = rows with |date - anchor| <= 14 days
    anchor = target_end_date - pd.Timedelta(days=364)
    window_mask = (df["date"] - anchor).abs() <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) > 0:
        # Main mechanism: median of all rows in the ±14-day window around the 52-week analogue
        forecast = float(window_rows["admissions"].median())
    else:
        # Step 5: anchor2 = target_end_date - 728 days (104 weeks / 2 years prior)
        anchor2 = target_end_date - pd.Timedelta(days=728)
        window2_mask = (df["date"] - anchor2).abs() <= pd.Timedelta(days=14)
        window2_rows = df[window2_mask]

        if len(window2_rows) > 0:
            forecast = float(window2_rows["admissions"].median())
        else:
            # Step 6: median of rows in target_end_date.month of target_end_date.year - 1
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1
            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            month_rows = df[month_mask]

            if len(month_rows) > 0:
                forecast = float(month_rows["admissions"].median())
            else:
                # Overall median of all history
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = float(df["admissions"].median())
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```