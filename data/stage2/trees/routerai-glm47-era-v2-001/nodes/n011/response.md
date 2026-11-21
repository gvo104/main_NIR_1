```python
"""
Forecast one-week-ahead influenza hospital admissions using a Robust Seasonal Weighted Average.

This model improves upon the parent 'Last Value' persistence model by explicitly
accounting for the strong seasonal nature of influenza data. It predicts the
target week based on the weighted average of the most recent occurrences of
that week-of-year in the historical data.

Improvement: It now strictly filters historical data to ensure no future observations
are used, aligning with the 'reference_date' provided in the task description.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    # Load history
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    output_path = Path("working/prediction.json")

    # Read CSV, parsing dates and converting to pandas datetime objects
    try:
        df = pd.read_csv(history_path, parse_dates=["date"])
    except Exception as e:
        raise ValueError(f"Failed to load history: {e}")

    if df.empty:
        raise ValueError("history is empty")

    # Sort chronologically
    df = df.sort_values("date")

    # Load task constraints
    try:
        task = json.loads(task_path.read_text())
    except Exception as e:
        raise ValueError(f"Failed to load task: {e}")

    target_end_date = pd.to_datetime(task["target_end_date"])
    reference_date = pd.to_datetime(task["reference_date"])

    # Fix: isocalendar() returns a Series. Accessing .week column is more robust.
    # Also ensures we extract the correct integer week number.
    target_week = target_end_date.isocalendar().week[0]

    # Improvement: Filter history strictly up to reference_date to prevent future leakage
    # while respecting the provided task constraints.
    df = df[df['date'] <= reference_date]

    # Strategy: Seasonal Weighted Average
    # 1. Find historical data points that fall in the same week-of-year
    seasonal_data = df[df["date"].dt.isocalendar().week == target_week]

    if len(seasonal_data) > 0:
        # Sort by date descending to prioritize recent years
        seasonal_data = seasonal_data.sort_values("date", ascending=False)

        # Take the most recent N occurrences (N=4 to balance history and recency)
        # If less than 4 years of data exist for this season, take all available.
        recent_season = seasonal_data.head(4)

        # Calculate weighted average: more recent years get higher weights
        # Weights: [1, 2, 3, 4] for the most recent 4 years
        weights = np.arange(1, len(recent_season) + 1)
        prediction = np.average(recent_season["admissions"], weights=weights)
    else:
        # Fallback: Weighted Moving Average of the most recent history
        # This handles cases where the target is in a week before the first record
        # or where the seasonality pattern is not yet established.
        recent_history = df.sort_values("date", ascending=False).head(8)
        weights = np.arange(1, len(recent_history) + 1)
        prediction = np.average(recent_history["admissions"], weights=weights)

    # Ensure prediction is a finite non-negative number
    prediction = float(prediction)
    if prediction < 0:
        prediction = 0.0
    if not np.isfinite(prediction):
        # Fallback for extreme statistical outliers
        prediction = 0.0

    # Write output
    output_path.write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```