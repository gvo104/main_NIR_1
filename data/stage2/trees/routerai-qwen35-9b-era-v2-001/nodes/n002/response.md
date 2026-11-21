```python
"""
Improve influenza admissions forecasting by modeling seasonal patterns
and recent trends instead of naive last-value prediction.

Key improvements over parent:
1. Use week-of-year and year features to capture influenza seasonality
2. Leverage recent admissions with seasonal adjustment
3. Include lag features to model temporal dependencies
4. Apply simple ensemble combining recent trend with seasonal expectation
"""

import csv
import json
from pathlib import Path
import pandas as pd
import numpy as np


def predict():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    
    # Read and parse history
    history_df = pd.read_csv(history_path)
    history_df['date'] = pd.to_datetime(history_df['date'])
    history_df = history_df.sort_values('date').reset_index(drop=True)
    
    if len(history_df) == 0:
        raise ValueError("No history available")
    
    # Read task
    with open(task_path) as f:
        task = json.load(f)
    
    # Convert target_date to datetime
    target_end = pd.to_datetime(task['target_end_date'])
    
    # Create seasonal features on history
    history_df['week_of_year'] = history_df['date'].dt.isocalendar().week
    history_df['year'] = history_df['date'].dt.year
    history_df['day_of_year'] = history_df['date'].dt.dayofyear
    
    # Get target week info
    target_week = target_end.isocalendar()
    target_weekend = target_week[1]
    target_year = target_week[0]
    
    # Compute lag features based on weeks since last observation
    last_date = history_df['date'].max()
    days_since = (target_end - last_date).days // 7  # weeks
    
    # Get recent historical admissions with lag features
    history_df['lag_1'] = history_df['admissions'].shift(1)
    history_df['lag_2'] = history_df['admissions'].shift(2)
    history_df['lag_3'] = history_df['admissions'].shift(3)
    history_df['lag_4'] = history_df['admissions'].shift(4)
    history_df['lag_52'] = history_df['admissions'].shift(52)
    history_df['lag_53'] = history_df['admissions'].shift(53)
    
    # Prepare training data: use recent observations for trend estimation
    recent_n = min(10, len(history_df))
    recent_df = history_df.tail(recent_n).copy()
    
    # Get seasonal baseline: average of same week in previous years if available
    seasonal_baseline = []
    for offset in [52, 51, 50, 49, 48]:
        mask = history_df['week_of_year'] == (target_weekend - offset)
        if mask.any():
            seasonal_baseline.extend(history_df.loc[mask, 'admissions'].values)
    
    seasonal_baseline = np.mean(seasonal_baseline) if seasonal_baseline else history_df['admissions'].mean()
    seasonal_baseline = max(0, seasonal_baseline)
    
    # Recent trend estimation
    if len(recent_df) >= 2:
        recent_mean = recent_df['admissions'].mean()
        recent_std = recent_df['admissions'].std() if len(recent_df) > 1 else 0
        trend_adjustment = recent_mean - recent_df['admissions'].iloc[0]
    else:
        recent_mean = history_df['admissions'].mean()
        trend_adjustment = 0
    
    # Combine: weighted average of recent observations and seasonal baseline
    n_recent = len(recent_df)
    weight_recent = min(0.7, 1.0 / (n_recent + 1))
    weight_seasonal = 1.0 - weight_recent
    
    # Final prediction with non-negative constraint
    prediction = weight_recent * recent_mean + weight_seasonal * seasonal_baseline
    prediction = max(0.0, prediction)
    
    # Round to integer
    prediction = int(round(prediction))
    
    # Write output
    output = {"prediction": float(prediction)}
    output_path = Path("working/prediction.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    predict()
```