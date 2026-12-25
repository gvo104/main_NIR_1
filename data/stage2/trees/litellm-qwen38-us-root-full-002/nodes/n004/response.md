

```python
"""
Prior-year same-week seasonal anchor for weekly US influenza hospital admissions.

Mechanism: Influenza admissions are strongly seasonal. The 52-week-prior target
week is a date-specific signal that captures the seasonal pattern. The forecast
is the admissions value from the week exactly 52 weeks before target_end_date.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. Compute anchor_date = target_end_date - 52 weeks.
4. If exact date exists in history, use its admissions.
5. Otherwise, find the closest date within 7 days of anchor_date.
6. If none within 7 days, use median of admissions in [target-56w, target-48w].
7. If none in that range, use the most recent observation.
8. If history is empty, return 0.
9. Clip to >= 0.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()

    if df.empty:
        prediction = 0.0
    else:
        # Compute anchor date: exactly 52 weeks before target
        anchor_date = target_end_date - timedelta(weeks=52)

        # Try exact date match
        exact = df[df["date"] == anchor_date]
        if not exact.empty:
            prediction = float(exact.iloc[0]["admissions"])
        else:
            # Find closest date within 7 days of anchor
            day_diff = (df["date"] - anchor_date).dt.days.abs()
            candidates = df[day_diff <= 7]
            if not candidates.empty:
                # Get index of minimum absolute day difference
                best_idx = day_diff[candidates.index].idxmin()
                prediction = float(df.loc[best_idx, "admissions"])
            else:
                # Median of rows between target - 56 weeks and target - 48 weeks
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not window.empty:
                    prediction = float(window["admissions"].median())
                else:
                    # Fallback: most recent observation
                    prediction = float(df.loc[df["date"].idxmax(), "admissions"])

    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```