# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n012. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-130d792f2b0a4de89c5f970a8a48bd1a.py", line 85, in <module>
    main()
  File "/workspace/.stage0-130d792f2b0a4de89c5f970a8a48bd1a.py", line 44, in main
    target_week = target_end_date.isocalendar()[0][1]
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
TypeError: 'int' object is not subscriptable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-a002673a12b946c4ae3f97f91a244116.py", line 85, in <module>
    main()
  File "/workspace/.stage0-a002673a12b946c4ae3f97f91a244116.py", line 44, in main
    target_week = target_end_date.isocalendar()[0][1]
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
TypeError: 'int' object is not subscriptable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-d98200c2d62448d1902d279234df42f2.py", line 85, in <module>
    main()
  File "/workspace/.stage0-d98200c2d62448d1902d279234df42f2.py", line 44, in main
    target_week = target_end_date.isocalendar()[0][1]
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
TypeError: 'int' object is not subscriptable

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Forecast one-week-ahead influenza hospital admissions using a Seasonal Weighted Average.

This model improves upon the parent 'Last Value' persistence model by explicitly
accounting for the strong seasonal nature of influenza data. It predicts the
target week based on the weighted average of the most recent occurrences of
that week-of-year in the historical data. If insufficient seasonal data exists
(e.g., predicting for a week before the first historical record), it falls back
to a weighted moving average of the most recent weeks to smooth noise and
capture short-term trends.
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

    try:
        # Read CSV, parsing dates and converting to pandas datetime objects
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
    target_week = target_end_date.isocalendar()[0][1]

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

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
