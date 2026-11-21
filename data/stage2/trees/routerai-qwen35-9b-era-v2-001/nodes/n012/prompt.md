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

sample_id: n012. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-5aa605b77ba9496fa987a3dceb2cde09.py", line 114, in <module>
    main()
  File "/workspace/.stage0-5aa605b77ba9496fa987a3dceb2cde09.py", line 106, in main
    prediction = train_and_predict(history_df, target_end_date)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-5aa605b77ba9496fa987a3dceb2cde09.py", line 74, in train_and_predict
    model.fit(X_scaled, y)
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 1473, in wrapper
    return fit_method(estimator, *args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/linear_model/_ridge.py", line 1242, in fit
    X, y = self._validate_data(
           ^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 650, in _validate_data
    X, y = check_X_y(X, y, **check_params)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1273, in check_X_y
    X = check_array(
        ^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1059, in check_array
    _assert_all_finite(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 126, in _assert_all_finite
    _assert_all_finite_element_wise(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 175, in _assert_all_finite_element_wise
    raise ValueError(msg_err)
ValueError: Input X contains NaN.
Ridge does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing values encoded as NaNs natively. Alternatively, it is possible to preprocess the data, for instance by using an imputer transformer in a pipeline or drop samples with missing values. See https://sciki
- Traceback (most recent call last):
  File "/workspace/.stage0-0988ae7325c744c2be4bc13e6063fb5a.py", line 114, in <module>
    main()
  File "/workspace/.stage0-0988ae7325c744c2be4bc13e6063fb5a.py", line 106, in main
    prediction = train_and_predict(history_df, target_end_date)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-0988ae7325c744c2be4bc13e6063fb5a.py", line 74, in train_and_predict
    model.fit(X_scaled, y)
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 1473, in wrapper
    return fit_method(estimator, *args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/linear_model/_ridge.py", line 1242, in fit
    X, y = self._validate_data(
           ^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 650, in _validate_data
    X, y = check_X_y(X, y, **check_params)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1273, in check_X_y
    X = check_array(
        ^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1059, in check_array
    _assert_all_finite(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 126, in _assert_all_finite
    _assert_all_finite_element_wise(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 175, in _assert_all_finite_element_wise
    raise ValueError(msg_err)
ValueError: Input X contains NaN.
Ridge does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing values encoded as NaNs natively. Alternatively, it is possible to preprocess the data, for instance by using an imputer transformer in a pipeline or drop samples with missing values. See https://sciki
- Traceback (most recent call last):
  File "/workspace/.stage0-8c532940035141f3b1a20bbe20a70b47.py", line 114, in <module>
    main()
  File "/workspace/.stage0-8c532940035141f3b1a20bbe20a70b47.py", line 106, in main
    prediction = train_and_predict(history_df, target_end_date)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-8c532940035141f3b1a20bbe20a70b47.py", line 74, in train_and_predict
    model.fit(X_scaled, y)
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 1473, in wrapper
    return fit_method(estimator, *args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/linear_model/_ridge.py", line 1242, in fit
    X, y = self._validate_data(
           ^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/base.py", line 650, in _validate_data
    X, y = check_X_y(X, y, **check_params)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1273, in check_X_y
    X = check_array(
        ^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1059, in check_array
    _assert_all_finite(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 126, in _assert_all_finite
    _assert_all_finite_element_wise(
  File "/usr/local/lib/python3.12/site-packages/sklearn/utils/validation.py", line 175, in _assert_all_finite_element_wise
    raise ValueError(msg_err)
ValueError: Input X contains NaN.
Ridge does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing values encoded as NaNs natively. Alternatively, it is possible to preprocess the data, for instance by using an imputer transformer in a pipeline or drop samples with missing values. See https://sciki

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Improve weekly influenza admissions forecasting by incorporating temporal features
and using regression-based prediction instead of simple last-value copy.

Key improvements over parent:
1. Extracts seasonal features (week of year, month, day of year) from dates
2. Uses lag features to capture temporal patterns and trends
3. Applies Ridge regression model trained on historical patterns
4. Handles seasonal influenza patterns better than naive last-value forecast
5. Includes intercept and lag features to capture mean and recent trends
"""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

input_dir = Path("input")
history_path = input_dir / "history.csv"
task_path = input_dir / "task.json"
working_dir = Path("working")
prediction_path = working_dir / "prediction.json"


def load_data():
    history = []
    with history_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            history.append(row)
    if not history:
        raise ValueError("history is empty")
    history_df = pd.DataFrame(history)
    history_df["date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("date").reset_index(drop=True)
    task = json.loads(task_path.read_text(encoding="utf-8"))
    target_end_date = pd.to_datetime(task["target_end_date"])
    return history_df, task, target_end_date


def extract_features(df):
    df = df.copy()
    df["week_of_year"] = df["date"].dt.isocalendar().week
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["week_of_year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df


def create_lag_features(df, max_lag=52):
    df = df.copy()
    for lag in [1, 2, 4, 8, 13, 26, 52]:
        df[f"lag_{lag}"] = df["admissions"].shift(lag)
    return df


def train_and_predict(history_df, target_end_date):
    history_df = extract_features(history_df)
    history_df = create_lag_features(history_df, max_lag=52)

    X = history_df[
        ["week_of_year", "month", "day_of_year"]
        + [f"lag_{lag}" for lag in [1, 2, 4, 8, 13, 26, 52]]
    ]
    y = history_df["admissions"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=1.0)
    model.fit(X_scaled, y)

    # Find most recent Saturday <= issue_date
    last_date = history_df["date"].max()
    target_week = target_end_date + pd.Timedelta(days=-(target_end_date.day % 7))
    if target_week.day == 0:
        target_week -= pd.Timedelta(days=6)

    # Extract target features for prediction
    target_features = {
        "week_of_year": target_week.isocalendar().week,
        "month": target_week.month,
        "day_of_year": target_week.dayofyear,
    }

    for lag in [1, 2, 4, 8, 13, 26, 52]:
        target_features[f"lag_{lag}"] = (
            history_df["admissions"].iloc[-lag] if len(history_df) >= lag else 0
        )

    X_target = [target_features[feature] for feature in target_features.keys()]
    X_target_scaled = scaler.transform(X_target)

    prediction = model.predict(X_target_scaled)[0]

    # Ensure non-negative finite prediction
    prediction = max(0.0, min(float(prediction), 1e6))
    return prediction


def main():
    history_df, task, target_end_date = load_data()
    prediction = train_and_predict(history_df, target_end_date)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.write_text(
        json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
