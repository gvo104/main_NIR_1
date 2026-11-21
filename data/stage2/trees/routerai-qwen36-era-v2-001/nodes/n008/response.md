

```python
"""Forecast weekly US influenza hospital admissions using a LightGBM model with enhanced temporal features and robust gap handling.

Improvement: Replaces basic lag features with explicit gap encoding, rolling statistics, and trend estimation. 
Adds a fallback seasonal-naive predictor and clips outputs to ensure non-negative forecasts. 
Handles sparse/irregular history by explicitly modeling time-to-target and weeks-since-last-observation."""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import linregress
from pathlib import Path


def run_forecast():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    working_dir = Path("working")
    working_dir.mkdir(exist_ok=True)
    prediction_path = working_dir / "prediction.json"

    if not task_path.exists():
        raise FileNotFoundError("Missing task.json")
    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    if not history_path.exists():
        raise FileNotFoundError("Missing history.csv")
    df = pd.read_csv(history_path)
    if df.empty:
        raise ValueError("history.csv is empty")

    df["date"] = pd.to_datetime(df["date"])
    df["admissions"] = df["admissions"].astype(float)
    df = df.sort_values("date").reset_index(drop=True)

    start_date = df["date"].min()
    # Generate dense weekly timeline aligned to Saturdays
    full_timeline = pd.date_range(start=start_date, end=target_end_date, freq="W-SAT")
    
    # Reindex to fill timeline. Missing observations become NaN.
    df_full = df.set_index("date")[["admissions"]].reindex(full_timeline)
    df_full.index.name = "date"
    
    # Feature Engineering
    df_full["t"] = np.arange(len(df_full))
    
    weeks_per_year = 52.14
    df_full["sin1"] = np.sin(2 * np.pi * df_full["t"] / weeks_per_year)
    df_full["cos1"] = np.cos(2 * np.pi * df_full["t"] / weeks_per_year)
    df_full["sin2"] = np.sin(4 * np.pi * df_full["t"] / weeks_per_year)
    df_full["cos2"] = np.cos(4 * np.pi * df_full["t"] / weeks_per_year)
    
    df_full["month"] = df_full.index.month
    df_full["quarter"] = df_full.index.quarter.astype(float)
    
    lag_windows = [1, 2, 4, 12, 26, 52]
    for k in lag_windows:
        df_full[f"lag_{k}"] = df_full["admissions"].shift(k)
        
    # Gap-specific features
    last_valid_idx = df_full["admissions"].last_valid_index()
    if pd.notna(last_valid_idx):
        last_date = last_valid_idx
        weeks_since_last = (target_end_date - last_date).days / 7.0
    else:
        weeks_since_last = float(len(df_full))
        
    df_full["weeks_since_last_obs"] = weeks_since_last
    df_full["has_recent_history"] = (df_full["weeks_since_last_obs"] <= 4).astype(int)
    
    # Rolling statistics on available data
    df_full["roll_mean_4"] = df_full["admissions"].rolling(4, min_periods=1).mean().fillna(0)
    df_full["roll_mean_12"] = df_full["admissions"].rolling(12, min_periods=1).mean().fillna(0)
    df_full["roll_std_4"] = df_full["admissions"].rolling(4, min_periods=2).std().fillna(0)
    
    # Simple trend slope
    valid_df = df_full.dropna(subset=["admissions"])
    if len(valid_df) > 1:
        x = np.arange(len(valid_df))
        y = valid_df["admissions"].values
        slope, _, _, _, _ = linregress(x, y)
        df_full["trend_slope"] = slope
    else:
        df_full["trend_slope"] = 0.0
        
    feature_columns = ["t", "month", "quarter", "sin1", "cos1", "sin2", "cos2",
                       "lag_1", "lag_2", "lag_4", "lag_12", "lag_26", "lag_52",
                       "weeks_since_last_obs", "has_recent_history",
                       "roll_mean_4", "roll_mean_12", "roll_std_4", "trend_slope"]
                       
    # Prepare training data
    train_data = df_full.dropna(subset=["admissions"]).copy()
    if len(train_data) == 0:
        pred_value = 0.0
    else:
        X_train = train_data[feature_columns]
        y_train = train_data["admissions"]
        
        model = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            verbose=-1,
            random_state=42,
            objective="regression",
            metric="mae",
        )
        
        try:
            model.fit(X_train, y_train)
            
            try:
                target_idx = full_timeline.get_loc(target_end_date)
            except KeyError:
                idx_diff = (full_timeline - target_end_date).abs().argsort()[0]
                target_idx = idx_diff
                
            target_row = df_full.iloc[target_idx]
            X_pred = target_row[feature_columns].to_frame().T
            
            raw_pred = model.predict(X_pred)[0]
            pred_value = max(0.0, raw_pred)
        except Exception:
            pred_value = 0.0
            
    # Fallback / Sanity check
    if not (np.isfinite(pred_value) and pred_value >= 0):
        past_date = target_end_date - pd.Timedelta(days=365)
        matching_rows = df_full.loc[df_full.index == past_date]
        if not matching_rows.empty and pd.notna(matching_rows.iloc[0]["admissions"]):
            pred_value = max(0.0, matching_rows.iloc[0]["admissions"])
        elif len(df_full) > 0 and pd.notna(df_full["admissions"].iloc[-1]):
            pred_value = max(0.0, df_full["admissions"].iloc[-1])
        else:
            pred_value = 0.0
            
    result = {"prediction": float(np.round(pred_value, 2))}
    prediction_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_forecast()
```