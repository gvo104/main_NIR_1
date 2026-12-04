```python
"""Forecast weekly US influenza hospital admissions using a LightGBM regression model.
   
 Improvement: Replaces the naive persistence baseline with a Gradient Boosted Decision Tree 
 model trained on a dense weekly timeline. Features include absolute time, Fourier seasonal 
 terms, and multiple lag features. This approach captures trend, seasonality, and 
 autocorrelation while robustly handling missing weeks and large lags to the target date 
 by leveraging NaN-aware splitting."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

def run_forecast():
    """Execute the forecasting pipeline."""
    
    # Paths
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    working_dir = Path("working")
    working_dir.mkdir(exist_ok=True)
    prediction_path = working_dir / "prediction.json"

    # Load Task Metadata
    if not task_path.exists():
        raise FileNotFoundError("Missing task.json")
    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)
        
    target_end_date = pd.to_datetime(task["target_end_date"])
    
    # Load History
    if not history_path.exists():
        raise FileNotFoundError("Missing history.csv")
    df = pd.read_csv(history_path)
    if df.empty:
        raise ValueError("history.csv is empty")
        
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    
    # Construct a dense weekly timeline from the earliest history date to the target date.
    # This handles gaps and ensures lags correspond to calendar weeks.
    start_date = df["date"].min()
    full_timeline = pd.date_range(start=start_date, end=target_end_date, freq="W-SAT")
    
    # Reindex to fill the timeline. Missing observations become NaN.
    df_full = df.set_index("date")[["admissions"]].reindex(full_timeline)
    df_full.index.name = "date"
    
    # Feature Engineering
    # 1. Time index (trend)
    df_full["t"] = np.arange(len(df_full))
    
    # 2. Seasonal features (Fourier series for smooth yearly seasonality)
    weeks_per_year = 52.14
    df_full["sin1"] = np.sin(2 * np.pi * df_full["t"] / weeks_per_year)
    df_full["cos1"] = np.cos(2 * np.pi * df_full["t"] / weeks_per_year)
    df_full["sin2"] = np.sin(4 * np.pi * df_full["t"] / weeks_per_year)
    df_full["cos2"] = np.cos(4 * np.pi * df_full["t"] / weeks_per_year)
    
    # 3. Calendar features
    df_full["month"] = df_full.index.month
    df_full["dayofyear"] = df_full.index.dayofyear
    
    # 4. Lag features (capturing autocorrelation)
    # Lags are calculated on the dense timeline, so they respect the calendar structure.
    # Missing values propagate as NaN, which LightGBM handles by learning split directions.
    lag_windows = [1, 2, 4, 12, 26, 52]
    for k in lag_windows:
        df_full[f"lag_{k}"] = df_full["admissions"].shift(k)
        
    # Prepare Training Data
    # We only train on rows where admissions were actually observed (non-NaN).
    train_data = df_full.dropna(subset=["admissions"]).copy()
    
    feature_columns = ["t", "month", "dayofyear", "sin1", "cos1", "sin2", "cos2"]
    feature_columns += [f"lag_{k}" for k in lag_windows]
    
    X_train = train_data[feature_columns]
    y_train = train_data["admissions"]
    
    # Train LightGBM Regressor
    # Optimized for MAE to match the evaluation metric.
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        verbose=-1,
        random_state=42,
        objective="regression",
        metric="mae"
    )
    
    model.fit(X_train, y_train)
    
    # Prediction
    # Locate the target week in the timeline
    try:
        target_idx = full_timeline.get_loc(target_end_date)
    except KeyError:
        # Fallback: if target date is outside the generated range (unlikely given logic),
        # predict using the last available information or zero.
        pred_value = 0.0
    else:
        target_row = df_full.iloc[target_idx]
        X_pred = target_row[feature_columns].to_frame().T
        
        # Predict and enforce non-negative constraint
        raw_pred = model.predict(X_pred)[0]
        pred_value = max(0.0, raw_pred)
        
    # Output Result
    result = {"prediction": float(pred_value)}
    prediction_path.write_text(json.dumps(result) + "\n", encoding="utf-8")

if __name__ == "__main__":
    run_forecast()
```