# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n007. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9934.753594905438. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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
        metric="mae",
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

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
