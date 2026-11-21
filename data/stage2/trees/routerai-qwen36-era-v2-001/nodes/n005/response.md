

```python
"""
Forecasting program for weekly US influenza hospital admissions.
Improvement: Replaces the parent's static seasonal average with a 
LightGBM regressor trained on date-derived seasonal and temporal features. 
This captures non-linear seasonal patterns, inter-annual trends, and 
recent dynamics (lags/rolling statistics) while remaining robust to 
irregular release gaps and lags up to 203 days.
"""
import json
import math
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path


def main():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    output_dir = Path("working")
    output_path = output_dir / "prediction.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(history_path)
        if df.empty:
            raise ValueError("Empty history")
            
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        with task_path.open("r") as f:
            task = json.load(f)
        target_date = pd.to_datetime(task["target_end_date"])

        # Constraint: never use future observations
        valid = df[df["date"] <= target_date].copy()
        if valid.empty:
            pred = 0.0
        else:
            d_arr = valid["date"].values
            ads = valid["admissions"].values.astype(float)
            n = len(valid)
            X = np.zeros((n, 9))
            y = ads.copy()
            
            for i in range(n):
                d = d_arr[i]
                doy = d.dayofyear
                month = d.month
                
                # Cyclical seasonal features
                X[i, 0] = math.sin(2 * math.pi * doy / 365.25)
                X[i, 1] = math.cos(2 * math.pi * doy / 365.25)
                X[i, 2] = math.sin(2 * math.pi * month / 12)
                X[i, 3] = math.cos(2 * math.pi * month / 12)
                X[i, 4] = d.year
                
                # Lag 7 days (closest observation on or before d-7)
                t7 = d - pd.Timedelta(days=7)
                diff7 = (t7 - d_arr)
                idx7 = np.where(diff7 >= pd.Timedelta(days=0))[0]
                X[i, 5] = ads[idx7[np.argmin(diff7[idx7])]] if len(idx7) > 0 else 0.0
                
                # Lag 365 days (closest observation on or before d-365)
                t52 = d - pd.Timedelta(days=365)
                diff52 = (t52 - d_arr)
                idx52 = np.where(diff52 >= pd.Timedelta(days=0))[0]
                X[i, 6] = ads[idx52[np.argmin(diff52[idx52])]] if len(idx52) > 0 else 0.0
                
                # Rolling mean 28 days (exclusive of current)
                s28 = d - pd.Timedelta(days=28)
                m28 = (d_arr >= s28) & (d_arr < d)
                X[i, 7] = np.mean(ads[m28]) if np.any(m28) else 0.0
                
                # Rolling mean 365 days (exclusive of current)
                s365 = d - pd.Timedelta(days=365)
                m365 = (d_arr >= s365) & (d_arr < d)
                X[i, 8] = np.mean(ads[m365]) if np.any(m365) else 0.0

            # Conservative LightGBM configuration to prevent overfitting on small histories
            params = {
                "objective": "regression",
                "metric": "mae",
                "boosting_type": "gbdt",
                "num_leaves": 12,
                "learning_rate": 0.05,
                "n_estimators": 40,
                "min_child_samples": 3,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 1.0,
                "verbose": -1,
                "seed": 42
            }
            train_data = lgb.Dataset(X, label=y)
            model = lgb.train(params, train_data)
            
            # Engineer features for target date
            t_X = np.zeros((1, 9))
            t_doy = target_date.dayofyear
            t_month = target_date.month
            t_X[0, 0] = math.sin(2 * math.pi * t_doy / 365.25)
            t_X[0, 1] = math.cos(2 * math.pi * t_doy / 365.25)
            t_X[0, 2] = math.sin(2 * math.pi * t_month / 12)
            t_X[0, 3] = math.cos(2 * math.pi * t_month / 12)
            t_X[0, 4] = target_date.year
            
            t7 = target_date - pd.Timedelta(days=7)
            diff7 = (t7 - d_arr)
            idx7 = np.where(diff7 >= pd.Timedelta(days=0))[0]
            t_X[0, 5] = ads[idx7[np.argmin(diff7[idx7])]] if len(idx7) > 0 else 0.0
            
            t52 = target_date - pd.Timedelta(days=365)
            diff52 = (t52 - d_arr)
            idx52 = np.where(diff52 >= pd.Timedelta(days=0))[0]
            t_X[0, 6] = ads[idx52[np.argmin(diff52[idx52])]] if len(idx52) > 0 else 0.0
            
            s28 = target_date - pd.Timedelta(days=28)
            m28 = (d_arr >= s28) & (d_arr <= target_date)
            t_X[0, 7] = np.mean(ads[m28]) if np.any(m28) else 0.0
            
            s365 = target_date - pd.Timedelta(days=365)
            m365 = (d_arr >= s365) & (d_arr <= target_date)
            t_X[0, 8] = np.mean(ads[m365]) if np.any(m365) else 0.0
            
            pred = model.predict(t_X)[0]
            
        pred = max(0.0, pred)
    except Exception as e:
        print(f"Prediction failed: {e}")
        pred = 0.0

    with open(output_path, "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```