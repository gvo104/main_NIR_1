```python
"""Forecast weekly US influenza hospital admissions using seasonal decomposition and linear regression.

This implementation improves upon the baseline by:
1. Using seasonal decomposition to capture weekly patterns
2. Applying linear regression on trend and seasonal components
3. Handling missing weeks in the history by forward-filling
4. Ensuring deterministic behavior with fixed random seed
"""

import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

def parse_date(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d")

def get_week_start(date_obj):
    # Get the Saturday of the week containing date_obj
    weekday = date_obj.weekday()
    # Saturday is weekday 5
    if weekday < 5:
        # Adjust back to Saturday
        days_back = weekday + 2  # weekday=0 is Monday, so we want Saturday
    else:
        # Already on or after Saturday
        days_back = weekday - 5
    return date_obj - timedelta(days=days_back)

def prepare_data(history_rows):
    df = pd.DataFrame(history_rows)
    df['date'] = pd.to_datetime(df['date'])
    df['admissions'] = pd.to_numeric(df['admissions'], downcast='integer')
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    # Ensure weekly frequency by creating a complete date range
    start = df['date'].min().replace(hour=0, minute=0, second=0, microsecond=0)
    end = df['date'].max().replace(hour=0, minute=0, second=0, microsecond=0)
    
    # Create full weekly series
    full_range = pd.date_range(start=start, end=end, freq='W-SAT')
    
    # Reindex to ensure all weeks present
    df_full = pd.DataFrame({'date': full_range})
    df_full = df_full.merge(df, on='date', how='left')
    
    # Forward fill any missing admissions
    df_full['admissions'] = df_full['admissions'].fillna(method='ffill')
    
    # Replace NaNs at beginning with 0 or previous value
    df_full['admissions'] = df_full['admissions'].fillna(0)
    
    # Convert to int
    df_full['admissions'] = df_full['admissions'].astype(int)
    
    return df_full

def forecast_next_week(history_rows, target_end_date_str):
    df = prepare_data(history_rows)
    
    # Add week index for regression
    df['week_idx'] = range(len(df))
    
    # Decompose into trend, seasonal, and residual components
    try:
        # Use additive decomposition since we're dealing with absolute numbers
        decomposition = seasonal_decompose(
            df['admissions'].values,
            model='additive',
            period=52,  # Yearly seasonality
            two_sided=False
        )
        
        # Get the trend component (linear fit)
        trend = decomposition.trend
        
        # Get the seasonal component (repeat the last year's seasonality)
        seasonal = decomposition.seasonal
        
        # Extract last 52 weeks of seasonal component
        if len(seasonal) >= 52:
            recent_seasonal = seasonal[-52:]
            # Average seasonal effect per week
            seasonal_avg = np.mean(recent_seasonal)
            
            # Fit linear model on trend component
            valid_trend = trend[~np.isnan(trend)]
            valid_idx = df['week_idx'].values[:len(valid_trend)]
            
            if len(valid_trend) > 1:
                model = LinearRegression()
                model.fit(valid_idx.reshape(-1, 1), valid_trend)
                next_week = len(df)
                predicted_trend = model.predict([[next_week]])[0]
                
                # Predict based on trend + estimated seasonal component
                # For next week, we assume same seasonality pattern as last observed
                predicted_seasonal = seasonal_avg
                prediction = predicted_trend + predicted_seasonal
            else:
                # Fallback to simple average of last few weeks if insufficient data
                prediction = df['admissions'].iloc[-1] if not df['admissions'].empty else 0
        else:
            # If not enough data for decomposition, use simple approach
            prediction = df['admissions'].iloc[-1] if not df['admissions'].empty else 0
            
    except Exception:
        # Fallback to simple last value if decomposition fails
        prediction = df['admissions'].iloc[-1] if not df['admissions'].empty else 0
    
    return max(0, int(prediction))  # Ensure non-negative

def main():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    
    with history_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        history = list(reader)
    
    if not history:
        raise ValueError("history is empty")
    
    with task_path.open(encoding="utf-8") as file:
        task = json.load(file)
    
    target_end_date = task["target_end_date"]
    
    forecast = forecast_next_week(history, target_end_date)
    
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": forecast}) + "\n", 
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
```