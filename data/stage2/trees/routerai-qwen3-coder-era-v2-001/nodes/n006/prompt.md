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

sample_id: n006. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-a3f899368b274136a1267fe57b0655ac.py", line 165, in <module>
    main()
  File "/workspace/.stage0-a3f899368b274136a1267fe57b0655ac.py", line 150, in main
    if model_info[0] is None:
       ~~~~~~~~~~^^^
TypeError: 'NoneType' object is not subscriptable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-e2a22a7045be42d9bdf1d5990005a6df.py", line 165, in <module>
    main()
  File "/workspace/.stage0-e2a22a7045be42d9bdf1d5990005a6df.py", line 150, in main
    if model_info[0] is None:
       ~~~~~~~~~~^^^
TypeError: 'NoneType' object is not subscriptable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-6f04a15c47944a20a04c82334c180c6c.py", line 165, in <module>
    main()
  File "/workspace/.stage0-6f04a15c47944a20a04c82334c180c6c.py", line 150, in main
    if model_info[0] is None:
       ~~~~~~~~~~^^^
TypeError: 'NoneType' object is not subscriptable

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Forecast using a seasonal ARIMA model with exogenous variables.
This improves upon the naive approach of using the last observation
by capturing temporal patterns, seasonality, and trends in the data.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose


def load_and_prepare_data(filepath):
    """Load and prepare the historical data."""
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def create_features(df):
    """Create time-based features for modeling."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_winter"] = df["month"].isin([10, 11, 12, 1, 2, 3]).astype(int)

    # Add lagged features
    df["lag_1"] = df["admissions"].shift(1)
    df["lag_2"] = df["admissions"].shift(2)
    df["lag_4"] = df["admissions"].shift(4)
    df["lag_52"] = df["admissions"].shift(52)

    # Rolling averages
    df["rolling_mean_4"] = df["admissions"].rolling(window=4, min_periods=1).mean()
    df["rolling_mean_13"] = df["admissions"].rolling(window=13, min_periods=1).mean()

    # Seasonal decomposition to capture trend and seasonality
    try:
        decomposition = seasonal_decompose(
            df["admissions"].dropna(), model="additive", period=52
        )
        df["trend"] = decomposition.trend
        df["seasonal"] = decomposition.seasonal
    except:
        df["trend"] = 0
        df["seasonal"] = 0

    return df


def fit_model(df):
    """Fit a SARIMAX model with exogenous variables."""
    # Use all available data for training
    train_df = df.dropna()

    if len(train_df) < 52:
        # Not enough data, fall back to simple method
        return None

    # Define exogenous variables
    exog_vars = [
        "year",
        "month",
        "week",
        "day_of_week",
        "is_winter",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_52",
        "rolling_mean_4",
        "rolling_mean_13",
    ]

    exog_vars = [var for var in exog_vars if var in train_df.columns]

    # Ensure we have enough data points after dropping NaNs
    if len(train_df) < 52:
        return None

    # Fit SARIMAX model
    try:
        model = SARIMAX(
            train_df["admissions"],
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 52),
            exog=train_df[exog_vars],
        )

        fitted_model = model.fit(disp=False, maxiter=50)
        return fitted_model, exog_vars
    except Exception:
        return None, exog_vars


def forecast_one_week_ahead(model, exog_vars, df, task_data):
    """Forecast one week ahead using the fitted model."""
    # Get the last known values
    latest_row = df.iloc[-1].copy()
    latest_date = latest_row["date"]

    # Set up next week's features
    next_week_date = latest_date + pd.Timedelta(days=7)
    next_week = {
        "year": next_week_date.year,
        "month": next_week_date.month,
        "week": next_week_date.isocalendar().week,
        "day_of_week": next_week_date.dayofweek,
        "is_winter": int(next_week_date.month in [10, 11, 12, 1, 2, 3]),
    }

    # For lag features, take last known values
    for var in exog_vars:
        if var.startswith("lag_") or var.startswith("rolling"):
            if var in df.columns:
                next_week[var] = df[var].iloc[-1]
            else:
                next_week[var] = 0

    # Prepare exogenous variables for prediction
    exog_data = pd.DataFrame([next_week])[exog_vars].values.reshape(1, -1)

    # Forecast
    forecast = model.forecast(steps=1, exog=exog_data)
    predicted_value = max(0, forecast[0])  # Ensure non-negative

    return predicted_value


def main():
    # Load data
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")

    df = load_and_prepare_data(history_path)
    with open(task_path, "r") as f:
        task_data = json.load(f)

    # Create features
    df_with_features = create_features(df)

    # Fit model
    model_info = fit_model(df_with_features)

    if model_info[0] is None:
        # Fall back to last observation if modeling fails
        prediction = int(df.iloc[-1]["admissions"])
    else:
        model, exog_vars = model_info
        prediction = forecast_one_week_ahead(
            model, exog_vars, df_with_features, task_data
        )

    # Write prediction
    output_path = Path("working/prediction.json")
    output_path.write_text(json.dumps({"prediction": int(prediction)}) + "\n")


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
