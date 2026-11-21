

```python
"""Forecast weekly US influenza hospital admissions using a Gradient Boosting approach with 
cyclical seasonality encoding and temporal lag features.

Improvement over parent:
1. Uses Gradient Boosting (LightGBM) instead of OLS to capture non-linear trends and interactions.
2. Replaces one-hot encoding of 'week of year' with sin/cos transformations to enforce 
   smoothness and reduce feature dimensionality, improving generalization on sparse weeks.
3. Incorporates recent history ('last_adm') and a seasonal lag ('lag_52') as explicit features, 
   allowing the model to adjust forecasts based on immediate past and annual recurrence, 
   while accounting for the staleness of data via a 'gap' feature.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import lightgbm as lgb

def solve():
    # Define file paths
    hist_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    pred_dir = Path("working")
    pred_file = pred_dir / "prediction.json"

    # Create output directory if it doesn't exist
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Load historical data
    df = pd.read_csv(hist_path)
    df["date"] = pd.to_datetime(df["date"])

    # Load task configuration
    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)
    target_date = pd.to_datetime(task["target_end_date"])

    # Data Preparation
    # Sort by date to ensure chronological order
    df = df.sort_values("date").reset_index(drop=True)
    
    # Drop rows with missing admissions
    df_clean = df.dropna(subset=["admissions"])

    # Feature Engineering for Training
    # We treat each historical row as a training sample where:
    # Input: Features derived from history up to that row
    # Target: Admissions at that row
    
    X_train_data = []
    y_train_data = []
    
    # Precompute global stats for normalization
    min_history_date = df_clean["date"].iloc[0]
    max_history_date = df_clean["date"].iloc[-1]
    
    # Determine normalization span including target for consistency
    # This ensures the target's 't' feature falls within the range observed during training
    norm_span = (max(max_history_date, target_date) - min_history_date).total_seconds()
    if norm_span == 0: norm_span = 1.0

    for i in range(len(df_clean)):
        row = df_clean.iloc[i]
        current_date = row["date"]
        current_adm = row["admissions"]
        
        feats = {}
        
        # 1. Time Trend (Normalized)
        t_val = (current_date - min_history_date).total_seconds() / norm_span
        feats["t"] = t_val
        
        # 2. Cyclical Seasonality (ISO Week)
        iso_cal = current_date.isocalendar()
        w = iso_cal["week"]
        feats["woy_sin"] = np.sin(2 * np.pi * w / 52.0)
        feats["woy_cos"] = np.cos(2 * np.pi * w / 52.0)
        
        # 3. Recent History Features
        if i > 0:
            prev_row = df_clean.iloc[i-1]
            prev_adm = prev_row["admissions"]
            prev_date = prev_row["date"]
            
            feats["last_adm"] = prev_adm
            
            # Gap in weeks from previous observation to current
            gap_days = (current_date - prev_date).total_seconds() / (24 * 3600)
            feats["gap_weeks"] = gap_days / 7.0
            
            # Weighted recent history (decays with gap)
            feats["last_adm_weighted"] = prev_adm * np.exp(-feats["gap_weeks"] / 10.0)
        else:
            feats["last_adm"] = 0.0
            feats["gap_weeks"] = 0.0
            feats["last_adm_weighted"] = 0.0
            
        # 4. Seasonal Lag (Approx 52 weeks prior)
        # Search for the closest historical observation to (current_date - 52 weeks)
        target_lag_date = current_date - pd.Timedelta(weeks=52)
        
        # Calculate distances to all history dates
        diffs = (df_clean["date"] - target_lag_date).abs()
        closest_idx = diffs.idxmin()
        closest_diff = diffs[closest_idx]
        
        # Only use if reasonably close (within 2 weeks tolerance)
        if closest_diff <= pd.Timedelta(weeks=2):
             feats["lag_52"] = df_clean.loc[closest_idx, "admissions"]
        else:
             feats["lag_52"] = 0.0
             
        X_train_data.append(feats)
        y_train_data.append(current_adm)

    X_train = pd.DataFrame(X_train_data)
    y_train = np.array(y_train_data)
    
    # Ensure column types are float
    X_train = X_train.astype(float)
    
    # Model Configuration
    params = {
        'objective': 'regression',
        'metric': 'mae',
        'verbosity': -1,
        'n_estimators': 150,
        'max_depth': 4,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_data_in_leaf': 5,
        'reg_alpha': 1.0,
        'reg_lambda': 1.0,
        'random_state': 42
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    
    # Prediction Generation
    # Construct feature vector for target_date
    
    pred_feats = {}
    
    # 1. Time
    pred_feats["t"] = (target_date - min_history_date).total_seconds() / norm_span
    
    # 2. Seasonality
    iso = target_date.isocalendar()
    w = iso.week
    pred_feats["woy_sin"] = np.sin(2 * np.pi * w / 52.0)
    pred_feats["woy_cos"] = np.cos(2 * np.pi * w / 52.0)
    
    # 3. Recent History
    last_row = df_clean.iloc[-1]
    last_adm = last_row["admissions"]
    last_obs_date = last_row["date"]
    
    pred_feats["last_adm"] = last_adm
    
    gap_days = (target_date - last_obs_date).total_seconds() / (24 * 3600)
    pred_feats["gap_weeks"] = gap_days / 7.0
    pred_feats["last_adm_weighted"] = last_adm * np.exp(-pred_feats["gap_weeks"] / 10.0)
    
    # 4. Lag 52
    target_lag_date = target_date - pd.Timedelta(weeks=52)
    diffs = (df_clean["date"] - target_lag_date).abs()
    closest_idx = diffs.idxmin()
    closest_diff = diffs[closest_idx]
    
    if closest_diff <= pd.Timedelta(weeks=2):
         pred_feats["lag_52"] = df_clean.loc[closest_idx, "admissions"]
    else:
         pred_feats["lag_52"] = 0.0
         
    X_pred = pd.DataFrame([pred_feats])
    
    # Ensure all training columns exist in prediction (handle potential mismatch)
    for col in X_train.columns:
        if col not in X_pred.columns:
            X_pred[col] = 0.0
            
    # Make prediction
    raw_prediction = model.predict(X_pred)[0]
    
    # Enforce non-negativity constraint
    final_prediction = max(0.0, raw_prediction)
    
    # Write output
    result = {"prediction": round(final_prediction, 2)}
    pred_file.write_text(json.dumps(result) + "\n", encoding="utf-8")

if __name__ == "__main__":
    solve()
```