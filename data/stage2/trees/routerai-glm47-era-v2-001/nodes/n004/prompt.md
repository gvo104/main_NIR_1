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

sample_id: n004. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Matplotlib created a temporary cache directory at /tmp/matplotlib-unp7op79 because the default path (/home/runner/.config/matplotlib) is not a writable directory; it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/workspace/.stage0-6b60f755ff93480cab3be4772bd7c4bd.py", line 101, in <module>
    main()
  File "/workspace/.stage0-6b60f755ff93480cab3be4772bd7c4bd.py", line 83, in main
    model.fit(X_train, y_train)
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 1189, in fit
    super().fit(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 955, in fit
    self._Booster = train(
                    ^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/engine.py", line 282, in train
    booster = Booster(params=params, train_set=train_set)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 3637, in __init__
    train_set.construct()
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2576, in construct
    self._lazy_init(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2106, in _lazy_init
    data, feature_name, categorical_feature, self.pandas_categorical = _data_from_pandas(
                                                                       ^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 845, in _data_from_pandas
    target_dtype = np.result_type(*df_dtypes)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^
numpy.exceptions.DTypePromotionError: The DType <class 'numpy.dtypes.DateTime64DType'> could not be promoted by <class 'numpy.dtypes.Float64DType'>. This means that no common DType exists for the given inputs. For example they cannot be stored in a single array
- Matplotlib created a temporary cache directory at /tmp/matplotlib-ftcwhkpd because the default path (/home/runner/.config/matplotlib) is not a writable directory; it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/workspace/.stage0-a33c066d56364cc28591df407af16856.py", line 101, in <module>
    main()
  File "/workspace/.stage0-a33c066d56364cc28591df407af16856.py", line 83, in main
    model.fit(X_train, y_train)
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 1189, in fit
    super().fit(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 955, in fit
    self._Booster = train(
                    ^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/engine.py", line 282, in train
    booster = Booster(params=params, train_set=train_set)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 3637, in __init__
    train_set.construct()
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2576, in construct
    self._lazy_init(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2106, in _lazy_init
    data, feature_name, categorical_feature, self.pandas_categorical = _data_from_pandas(
                                                                       ^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 845, in _data_from_pandas
    target_dtype = np.result_type(*df_dtypes)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^
numpy.exceptions.DTypePromotionError: The DType <class 'numpy.dtypes.DateTime64DType'> could not be promoted by <class 'numpy.dtypes.Float64DType'>. This means that no common DType exists for the given inputs. For example they cannot be stored in a single array
- Matplotlib created a temporary cache directory at /tmp/matplotlib-mawmn5hf because the default path (/home/runner/.config/matplotlib) is not a writable directory; it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/workspace/.stage0-402efc5cad634208a3ca19c8d3edde39.py", line 101, in <module>
    main()
  File "/workspace/.stage0-402efc5cad634208a3ca19c8d3edde39.py", line 83, in main
    model.fit(X_train, y_train)
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 1189, in fit
    super().fit(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/sklearn.py", line 955, in fit
    self._Booster = train(
                    ^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/engine.py", line 282, in train
    booster = Booster(params=params, train_set=train_set)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 3637, in __init__
    train_set.construct()
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2576, in construct
    self._lazy_init(
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 2106, in _lazy_init
    data, feature_name, categorical_feature, self.pandas_categorical = _data_from_pandas(
                                                                       ^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/lightgbm/basic.py", line 845, in _data_from_pandas
    target_dtype = np.result_type(*df_dtypes)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^
numpy.exceptions.DTypePromotionError: The DType <class 'numpy.dtypes.DateTime64DType'> could not be promoted by <class 'numpy.dtypes.Float64DType'>. This means that no common DType exists for the given inputs. For example they cannot be stored in a single array

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Forecast one-week-ahead weekly US influenza hospital admissions using LightGBM
with lag and rolling window features to improve upon the naive persistence parent.
"""

import json
import pathlib
from datetime import datetime
import pandas as pd
import lightgbm as lgb
import numpy as np


def main():
    # Paths
    history_path = pathlib.Path("input/history.csv")
    task_path = pathlib.Path("input/task.json")
    prediction_path = pathlib.Path("working/prediction.json")

    # Load and parse data
    try:
        df = pd.read_csv(history_path, parse_dates=["date"])
        with open(task_path, "r") as f:
            task = json.load(f)
    except Exception as e:
        raise ValueError(f"Error loading input files: {e}")

    # Parse task dates
    reference_date = pd.to_datetime(task["reference_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Filter history to available data only
    df = df[df["date"] <= reference_date].sort_values("date").reset_index(drop=True)

    if df.empty:
        raise ValueError("No data available for forecasting.")

    # Feature Engineering
    # Create lag features to capture autocorrelation and seasonality
    lag_periods = [1, 2, 4, 8, 13, 26, 52]
    for lag in lag_periods:
        df[f"lag_{lag}"] = df["admissions"].shift(lag)

    # Create rolling mean features to smooth noise
    rolling_periods = [4, 8, 12]
    for w in rolling_periods:
        df[f"roll_{w}"] = df["admissions"].rolling(w).mean().shift(1)

    # Create date features
    df["dow"] = df["date"].dt.dayofweek
    df["woy"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month

    # Prepare training data
    # We train the model to predict the *next* week's admissions based on current features.
    # Target: 'admissions'
    # Features: all engineered columns
    target_col = "admissions"
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols]
    y = df[target_col]

    # Drop NaNs created by shifting/rolling
    valid_indices = ~(X.isna().any(axis=1) | y.isna())
    X_train = X[valid_indices]
    y_train = y[valid_indices]

    if len(X_train) < 2:
        # Fallback to parent logic if insufficient data for model training
        prediction = int(df["admissions"].iloc[-1])
    else:
        # Train LightGBM Regressor
        # Limiting depth and leaves to prevent overfitting on small datasets
        model = lgb.LGBMRegressor(
            num_leaves=31,
            max_depth=5,
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        # Prepare prediction input
        # Use the last available row's features
        last_row_features = X_train.iloc[[-1]]

        # Predict
        prediction = model.predict(last_row_features)[0]

    # Ensure nonnegative prediction
    prediction = max(0.0, prediction)

    # Save result
    with open(prediction_path, "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
