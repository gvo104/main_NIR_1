```python
"""
Forecast weekly US influenza hospital admissions using a Seasonal Lag Model.

Improvement over the parent implementation:
The parent uses a naive persistence forecast (last value). Influenza data
exhibits strong autocorrelation at lag 1 (daily correlation) and lag 52
(seasonal annual cycle). This program uses Ridge Regression to predict
hospital admissions based on these two features:
1. Admissions from the previous week (Lag 1).
2. Admissions from the same week last year (Lag 52).

If the necessary historical data for feature engineering is missing,
it gracefully falls back to the parent strategy (last value).
"""

import json
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

# Configuration
HISTORY_PATH = Path("input/history.csv")
TASK_PATH = Path("input/task.json")
PREDICTION_PATH = Path("working/prediction.json")

# Load and parse history
with HISTORY_PATH.open(newline="", encoding="utf-8") as file:
    df = pd.read_csv(file)

# Parse dates
df["date"] = pd.to_datetime(df["date"])

# Load task configuration
with TASK_PATH.open(encoding="utf-8") as file:
    task = json.load(file)

# Extract dates
target_end_date = pd.to_datetime(task["target_end_date"])
issue_date = pd.to_datetime(task["issue_date"])
reference_date = pd.to_datetime(task["reference_date"])

# Identify dates needed for features
# We need the value for the week immediately before target_end_date (Lag 1)
date_lag_1 = target_end_date - pd.Timedelta(days=7)

# We need the value for the same week last year (Lag 52)
date_lag_52 = target_end_date - pd.Timedelta(weeks=52)

# Helper to find value for a specific date, or return None if missing
def get_value_for_date(date_target):
    row = df[df["date"] == date_target]
    if not row.empty:
        return row["admissions"].iloc[0]
    return None

val_lag_1 = get_value_for_date(date_lag_1)
val_lag_52 = get_value_for_date(date_lag_52)

# Strategy: Use Ridge Regression if we have both features
prediction = None

if val_lag_1 is not None and val_lag_52 is not None:
    # Prepare training features
    # We assume the seasonality holds across the full history provided
    df["lag_1"] = df["admissions"].shift(1)
    df["lag_52"] = df["admissions"].shift(52)
    
    # Drop rows with NaN features (insufficient history for that row)
    # We keep the last row as a potential fallback candidate, though we check logic below
    train_df = df.dropna(subset=["lag_1", "lag_52"])
    
    if not train_df.empty:
        X = train_df[["lag_1", "lag_52"]]
        y = train_df["admissions"]
        
        # Train Ridge Regression
        # random_state ensures deterministic results
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X, y)
        
        # Prepare prediction features
        X_pred = [[val_lag_1, val_lag_52]]
        prediction = model.predict(X_pred)[0]

# Fallback to parent implementation (Last Value) if:
# 1. Features are missing (history gap)
# 2. Model could not be trained (empty training set)
if prediction is None:
    # Parent strategy: last known admission count
    prediction = df["admissions"].iloc[-1]

# Ensure nonnegative constraint
prediction = max(0.0, prediction)

# Output
Path("working").mkdir(parents=True, exist_ok=True)
with PREDICTION_PATH.open("w", encoding="utf-8") as file:
    json.dump({"prediction": prediction}, file, ensure_ascii=False)
```