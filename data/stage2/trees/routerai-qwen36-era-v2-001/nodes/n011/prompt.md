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

Validation succeeded on 35/35 origins. Parent MAE: 11989.362285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Forecast weekly US influenza hospital admissions by modeling temporal trend and seasonality.

This program improves upon a naive last-value forecast by fitting an Ordinary Least Squares (OLS)
regression model that captures the secular trend of influenza activity and its intra-annual
seasonality (weekly patterns). By mapping the target date to its position in the seasonal cycle
and projecting the learned trend, the model robustly handles large gaps between the last
historical observation and the target date, which frequently occur in the provided data.
"""

import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from pathlib import Path


def solve():
    # Define file paths
    hist_path = Path("input/history.csv")
    task_path = Path("input/task.json")
    pred_dir = Path("working")
    pred_file = pred_dir / "prediction.json"

    # Create output directory if it doesn't exist
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Load historical data
    # Expected columns: date, admissions
    df = pd.read_csv(hist_path)
    df["date"] = pd.to_datetime(df["date"])

    # Load task configuration
    # Expected keys: issue_date, reference_date, target_end_date
    with task_path.open(encoding="utf-8") as f:
        task = json.load(f)
    target_date = pd.to_datetime(task["target_end_date"])

    # Data Preparation
    # Sort by date to ensure chronological order
    df = df.sort_values("date").reset_index(drop=True)

    # Feature Engineering
    # 1. Temporal Trend: Continuous time index in weeks relative to the start of history.
    #    This captures the long-term increase or decrease in hospitalizations.
    t0 = df["date"].iloc[0]
    # Calculate fractional weeks to account for any irregular spacing (though data is weekly)
    df["t"] = (df["date"] - t0).dt.days / 7.0

    # 2. Seasonality: Week of the year (ISO week number, 1-53).
    #    This captures the recurring annual influenza season pattern.
    #    Using isocalendar to get robust week numbers.
    iso_cal = df["date"].dt.isocalendar()
    df["woy"] = iso_cal["week"]

    # Prepare Training Matrices
    # Drop any rows with missing admissions (sanity check)
    df_clean = df.dropna(subset=["admissions"])

    # Select features for regression
    # 't' for trend, 'woy' for seasonality
    X_raw = df_clean[["t", "woy"]]
    y_train = df_clean["admissions"].values

    # Encode 'woy' as one-hot encoded features (dummy variables).
    # drop_first=True prevents multicollinearity with the model's intercept.
    X_train = pd.get_dummies(X_raw, columns=["woy"], drop_first=True)

    # Fit the Linear Regression Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Prediction Generation
    # Map the target date to the feature space used during training.

    # 1. Trend component: Project time index forward to target_date.
    t_target = (target_date - t0).days / 7.0

    # 2. Seasonality component: Determine the week of year for the target date.
    #    pd.Timestamp.isocalendar() returns a tuple (year, week, weekday).
    target_iso = target_date.isocalendar()
    target_woy = target_iso[1]  # Index 1 corresponds to week number

    # Construct the feature vector for prediction, matching the columns of X_train.
    pred_features = []
    for col in X_train.columns:
        if col == "t":
            pred_features.append(t_target)
        elif col.startswith("woy_"):
            # Extract the week number from the column name (e.g., 'woy_41' -> 41)
            w = int(col.split("_")[1])
            # If the target week matches this dummy variable, activate it (1.0), else 0.0
            pred_features.append(1.0 if w == target_woy else 0.0)
        else:
            pred_features.append(0.0)

    X_pred = np.array([pred_features])

    # Make prediction
    raw_prediction = model.predict(X_pred)[0]

    # Enforce non-negativity constraint
    final_prediction = max(0.0, raw_prediction)

    # Write output
    # Rounding to 2 decimal places for clean numeric output
    result = {"prediction": round(final_prediction, 2)}
    pred_file.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    solve()
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
