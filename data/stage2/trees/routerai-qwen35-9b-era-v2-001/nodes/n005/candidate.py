"""
Improvement on Parent Model:

The parent model uses simple Ridge Regression with ordinal date and week features.
This improved model uses XGBoost with cyclical encoding for week/month and lag features
to better capture influenza seasonality. The cyclical encoding (sin/cos) properly handles
the wrap-around nature of weekly cycles, and lag features capture temporal dependencies.
XGBoost provides better non-linear modeling compared to linear Ridge regression.
"""

import json
import os
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb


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
    target_week = target_date.isocalendar()[1]
    target_month = target_date.month

    # Feature Engineering on History
    history_df["week"] = history_df["date"].dt.isocalendar().week.astype(int)
    history_df["month"] = history_df["date"].dt.month
    history_df["lag_1"] = history_df["admissions"].shift(1)
    history_df["lag_2"] = history_df["admissions"].shift(2)
    history_df["lag_3"] = history_df["admissions"].shift(3)
    history_df["lag_4"] = history_df["admissions"].shift(4)
    history_df["lag_7"] = history_df["admissions"].shift(7)
    history_df["lag_14"] = history_df["admissions"].shift(14)
    history_df["lag_21"] = history_df["admissions"].shift(21)
    history_df["lag_28"] = history_df["admissions"].shift(28)
    history_df["lag_35"] = history_df["admissions"].shift(35)
    history_df["lag_42"] = history_df["admissions"].shift(42)
    history_df["lag_49"] = history_df["admissions"].shift(49)
    history_df["lag_52"] = history_df["admissions"].shift(52)

    # Cyclical encoding for week of year
    history_df["week_sin"] = np.sin(2 * np.pi * history_df["week"] / 52)
    history_df["week_cos"] = np.cos(2 * np.pi * history_df["week"] / 52)
    history_df["month_sin"] = np.sin(2 * np.pi * history_df["month"] / 12)
    history_df["month_cos"] = np.cos(2 * np.pi * history_df["month"] / 12)

    # Remove rows with NaN due to lag features
    valid_rows = history_df.dropna(
        subset=[
            "admissions",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_4",
            "lag_7",
            "lag_14",
            "lag_21",
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_49",
            "lag_52",
        ]
    )

    # Prepare features
    feature_cols = [
        "week_sin",
        "week_cos",
        "month_sin",
        "month_cos",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_4",
        "lag_7",
        "lag_14",
        "lag_21",
        "lag_28",
        "lag_35",
        "lag_42",
        "lag_49",
        "lag_52",
    ]

    X = valid_rows[feature_cols].values
    y = valid_rows["admissions"].values

    # Handle edge case where not enough data
    if len(X) < 5:
        prediction = int(round(history_df["admissions"].mean()))
        prediction = max(0, prediction)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Train XGBoost model with regularization for stability
    model = xgb.XGBRegressor(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        objective="reg:squarederror",
        use_label_encoder=False,
        eval_metric="rmse",
        reg_alpha=0.1,
        reg_lambda=1.0,
    )
    model.fit(X, y)

    # Prepare target features
    target_week_sin = np.sin(2 * np.pi * target_week / 52)
    target_week_cos = np.cos(2 * np.pi * target_week / 52)
    target_month_sin = np.sin(2 * np.pi * target_month / 12)
    target_month_cos = np.cos(2 * np.pi * target_month / 12)

    # For lag features, use most recent available values or zero
    target_lags = [0.0] * 13
    for i, lag_col in enumerate(
        [
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_4",
            "lag_7",
            "lag_14",
            "lag_21",
            "lag_28",
            "lag_35",
            "lag_42",
            "lag_49",
            "lag_52",
        ]
    ):
        if i < 4:
            # Recent lags: use most recent admissions
            target_lags[i] = (
                history_df["admissions"].iloc[-1] if len(history_df) > 0 else 0.0
            )
        else:
            # Older lags: use corresponding lag if available, else 0
            if lag_col in valid_rows.columns:
                target_lags[i] = (
                    valid_rows[lag_col].iloc[-1] if len(valid_rows) > 0 else 0.0
                )
            else:
                target_lags[i] = 0.0

    X_new = np.array(
        [target_week_sin, target_week_cos, target_month_sin, target_month_cos]
        + target_lags
    ).reshape(1, -1)

    pred_float = model.predict(X_new)[0]

    # Ensure non-negative and integer
    prediction = max(0, int(round(pred_float)))

    # Write Output
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"prediction": prediction}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
