"""Forecast weekly US influenza hospital admissions using a regularized linear model combined with robust feature engineering.

Improvement: Replaces the tree-based approach with a Ridge regression model trained on explicitly engineered features,
including seasonal Fourier terms, multi-scale lags, rolling statistics, and forecast combinations. Missing observations
are handled via deterministic seasonal imputation and explicit gap indicators, ensuring stable predictions even when
the last history row lags the target by months."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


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
    df = df.sort_values("date").reset_index(drop=True)

    start_date = df["date"].min()
    full_timeline = pd.date_range(start=start_date, end=target_end_date, freq="W-SAT")

    df_full = df.set_index("date")[["admissions"]].reindex(full_timeline)
    df_full.index.name = "date"

    # Feature Engineering
    df_full["t"] = np.arange(len(df_full))
    df_full["month"] = df_full.index.month
    df_full["dayofyear"] = df_full.index.dayofyear

    W = 52.14
    for k in [1, 2, 3]:
        df_full[f"sin{k}"] = np.sin(2 * np.pi * k * df_full["t"] / W)
        df_full[f"cos{k}"] = np.cos(2 * np.pi * k * df_full["t"] / W)

    lag_windows = [1, 2, 4, 8, 12, 26, 52]
    for k in lag_windows:
        df_full[f"lag_{k}"] = df_full["admissions"].shift(k)

    df_full["roll_4"] = df_full["admissions"].rolling(4, min_periods=1).mean()
    df_full["roll_12"] = df_full["admissions"].rolling(12, min_periods=1).mean()

    # Gap features
    last_obs_t = df_full.loc[df_full["admissions"].notna(), "t"].ffill()
    df_full["weeks_since_last"] = df_full["t"] - last_obs_t

    # Baseline forecasts
    df_full["pred_persistence"] = df_full["admissions"].shift(1)
    df_full["pred_seasonal_naive"] = df_full["admissions"].shift(52)
    df_full["pred_ma4"] = df_full["roll_4"].shift(1)
    df_full["pred_ma12"] = df_full["roll_12"].shift(1)

    # Seasonal average for imputation
    seasonal_avg = (
        df_full[df_full["admissions"].notna()]
        .groupby(df_full.index.dayofyear)["admissions"]
        .mean()
    )

    feature_cols = ["t", "month", "dayofyear"]
    feature_cols += [f"sin{k}" for k in [1, 2, 3]] + [f"cos{k}" for k in [1, 2, 3]]
    feature_cols += [f"lag_{k}" for k in lag_windows]
    feature_cols += ["roll_4", "roll_12", "weeks_since_last"]
    feature_cols += ["pred_persistence", "pred_seasonal_naive", "pred_ma4", "pred_ma12"]

    def prepare_features(row):
        feats = {}
        for c in feature_cols:
            val = row[c]
            if pd.isna(val):
                if "lag" in c or "pred" in c:
                    dof = int(row["dayofyear"])
                    val = seasonal_avg.get(dof, 0.0)
                else:
                    val = 0.0
            feats[c] = float(val)
        return feats

    X_all = df_full.apply(prepare_features, axis=1).apply(pd.Series)
    y_all = df_full["admissions"]

    mask_train = y_all.notna()
    X_train = X_all[mask_train]
    y_train = y_all[mask_train]

    # Ridge regression with regularization to prevent overfitting on small datasets
    model = Ridge(alpha=5.0, fit_intercept=True, copy_X=True)
    model.fit(X_train, y_train)

    target_idx = full_timeline.get_loc(target_end_date)
    X_pred = X_all.iloc[[target_idx]]

    raw_pred = model.predict(X_pred)[0]
    pred_value = max(0.0, raw_pred)

    result = {"prediction": float(pred_value)}
    prediction_path.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_forecast()
