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

sample_id: n011. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 13313.857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Forecast weekly US influenza hospital admissions using seasonal decomposition and linear regression.

This implementation improves upon the baseline by:
1. Using seasonal decomposition to capture weekly patterns
2. Applying linear regression on trend and seasonal components
3. Handling missing weeks in the history by forward-filling
4. Ensuring deterministic behavior with fixed random seed
"""

import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta


def parse_date(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d")


def get_week_start(date_obj):
    # Get the Saturday of the week containing date_obj
    weekday = date_obj.weekday()
    # Saturday is weekday 5
    if weekday < 5:
        # Adjust back to Saturday
        days_back = weekday + 2  # weekday=0 is Monday, so we want Saturday
    else:
        # Already on or after Saturday
        days_back = weekday - 5
    return date_obj - timedelta(days=days_back)


def prepare_data(history_rows):
    df = pd.DataFrame(history_rows)
    df["date"] = pd.to_datetime(df["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], downcast="integer")

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure weekly frequency by creating a complete date range
    start = df["date"].min().replace(hour=0, minute=0, second=0, microsecond=0)
    end = df["date"].max().replace(hour=0, minute=0, second=0, microsecond=0)

    # Create full weekly series
    full_range = pd.date_range(start=start, end=end, freq="W-SAT")

    # Reindex to ensure all weeks present
    df_full = pd.DataFrame({"date": full_range})
    df_full = df_full.merge(df, on="date", how="left")

    # Forward fill any missing admissions
    df_full["admissions"] = df_full["admissions"].fillna(method="ffill")

    # Replace NaNs at beginning with 0 or previous value
    df_full["admissions"] = df_full["admissions"].fillna(0)

    # Convert to int
    df_full["admissions"] = df_full["admissions"].astype(int)

    return df_full


def forecast_next_week(history_rows, target_end_date_str):
    df = prepare_data(history_rows)

    # Add week index for regression
    df["week_idx"] = range(len(df))

    # Decompose into trend, seasonal, and residual components
    try:
        # Use additive decomposition since we're dealing with absolute numbers
        decomposition = seasonal_decompose(
            df["admissions"].values,
            model="additive",
            period=52,  # Yearly seasonality
            two_sided=False,
        )

        # Get the trend component (linear fit)
        trend = decomposition.trend

        # Get the seasonal component (repeat the last year's seasonality)
        seasonal = decomposition.seasonal

        # Extract last 52 weeks of seasonal component
        if len(seasonal) >= 52:
            recent_seasonal = seasonal[-52:]
            # Average seasonal effect per week
            seasonal_avg = np.mean(recent_seasonal)

            # Fit linear model on trend component
            valid_trend = trend[~np.isnan(trend)]
            valid_idx = df["week_idx"].values[: len(valid_trend)]

            if len(valid_trend) > 1:
                model = LinearRegression()
                model.fit(valid_idx.reshape(-1, 1), valid_trend)
                next_week = len(df)
                predicted_trend = model.predict([[next_week]])[0]

                # Predict based on trend + estimated seasonal component
                # For next week, we assume same seasonality pattern as last observed
                predicted_seasonal = seasonal_avg
                prediction = predicted_trend + predicted_seasonal
            else:
                # Fallback to simple average of last few weeks if insufficient data
                prediction = (
                    df["admissions"].iloc[-1] if not df["admissions"].empty else 0
                )
        else:
            # If not enough data for decomposition, use simple approach
            prediction = df["admissions"].iloc[-1] if not df["admissions"].empty else 0

    except Exception:
        # Fallback to simple last value if decomposition fails
        prediction = df["admissions"].iloc[-1] if not df["admissions"].empty else 0

    return max(0, int(prediction))  # Ensure non-negative


def main():
    history_path = Path("input/history.csv")
    task_path = Path("input/task.json")

    with history_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        history = list(reader)

    if not history:
        raise ValueError("history is empty")

    with task_path.open(encoding="utf-8") as file:
        task = json.load(file)

    target_end_date = task["target_end_date"]

    forecast = forecast_next_week(history, target_end_date)

    Path("working/prediction.json").write_text(
        json.dumps({"prediction": forecast}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
