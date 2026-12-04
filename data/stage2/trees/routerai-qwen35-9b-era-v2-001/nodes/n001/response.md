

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
    history_df = pd.read_csv(history_path, parse_dates=['date'])

    if history_df.empty:
        raise ValueError("history.csv is empty")

    # Load task
    if not task_path.exists():
        raise FileNotFoundError("task.json not found")
    with task_path.open('r', encoding='utf-8') as f:
        task = json.load(f)

    target_date_str = task.get("target_end_date")
    if not target_date_str:
        raise ValueError("target_end_date missing in task.json")

    target_date = pd.to_datetime(target_date_str)

    # Feature Engineering on History
    history_df['date_ord'] = history_df['date'].astype('int64') // 10**9
    history_df['date_ord'] = pd.to_datetime(history_df['date']).apply(lambda x: x.toordinal())
    history_df['week'] = history_df['date'].dt.isocalendar().week.astype(int)
    
    # Ensure target date is valid
    target_date = pd.Timestamp(target_date)
    target_ord = target_date.toordinal()
    target_week = target_date.isocalendar()[1]

    # Prepare Features
    # Using Ridge Regression with L2 regularization
    X = history_df[['date_ord', 'week']].values
    y = history_df['admissions'].astype(float).values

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
    with output_path.open('w', encoding='utf-8') as f:
        json.dump({"prediction": prediction}, f)
        f.write('\n')

if __name__ == "__main__":
    main()
```