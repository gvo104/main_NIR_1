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

sample_id: n004. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 15130.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Improvement on Parent Model:
The parent model uses Last Observation Carried Forward (LOCF), which fails to account for influenza seasonality.
This model uses Ridge Regression with features 'date' (ordinal) and 'week_of_year'.
'date' captures long-term trends and time gaps, while 'week_of_year' captures annual seasonal patterns.
This allows the model to predict future weeks based on historical seasonal cycles rather than the immediate past.
"""

import json
import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge


def main():
    # Paths
    history_path = Path("./input/history.csv")
    task_path = Path("./input/task.json")
    output_path = Path("./working/prediction.json")

    # Ensure working directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load history
    if not history_path.exists():
        raise FileNotFoundError("history.csv not found")
    history_df = pd.read_csv(history_path, parse_dates=["date"])

    if history_df.empty:
        raise ValueError("history.csv is empty")

    # Load task
    if not task_path.exists():
        raise FileNotFoundError("task.json not found")
    with task_path.open("r", encoding="utf-8") as f:
        task = json.load(f)

    target_date_str = task.get("target_end_date")
    if not target_date_str:
        raise ValueError("target_end_date missing in task.json")

    target_date = pd.to_datetime(target_date_str)

    # Feature Engineering on History
    history_df["date_ord"] = history_df["date"].astype("int64") // 10**9
    history_df["date_ord"] = pd.to_datetime(history_df["date"]).apply(
        lambda x: x.toordinal()
    )
    history_df["week"] = history_df["date"].dt.isocalendar().week.astype(int)

    # Ensure target date is valid
    target_date = pd.Timestamp(target_date)
    target_ord = target_date.toordinal()
    target_week = target_date.isocalendar()[1]

    # Prepare Features
    # Using Ridge Regression with L2 regularization
    X = history_df[["date_ord", "week"]].values
    y = history_df["admissions"].astype(float).values

    # Handle case where no history exists (already checked empty)
    if len(X) == 0:
        raise ValueError("No valid history data points")

    # Model Training
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X, y)

    # Prediction for Target Date
    X_new = np.array([[target_ord, target_week]])
    pred_float = model.predict(X_new)[0]

    # Ensure non-negative and integer
    prediction = max(0, int(round(pred_float)))

    # Write Output
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"prediction": prediction}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
