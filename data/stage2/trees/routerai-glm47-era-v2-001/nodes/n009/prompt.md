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

sample_id: n009. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-42feac6047f649d3b31c08df566d4239.py", line 100, in <module>
    json.dump({"prediction": prediction}, file, ensure_ascii=False)
  File "/usr/local/lib/python3.12/json/__init__.py", line 179, in dump
    for chunk in iterable:
                 ^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 432, in _iterencode
    yield from _iterencode_dict(o, _current_indent_level)
  File "/usr/local/lib/python3.12/json/encoder.py", line 406, in _iterencode_dict
    yield from chunks
  File "/usr/local/lib/python3.12/json/encoder.py", line 439, in _iterencode
    o = _default(o)
        ^^^^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
TypeError: Object of type int64 is not JSON serializable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-69a429e6153640ba91250a92cc57a0a3.py", line 100, in <module>
    json.dump({"prediction": prediction}, file, ensure_ascii=False)
  File "/usr/local/lib/python3.12/json/__init__.py", line 179, in dump
    for chunk in iterable:
                 ^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 432, in _iterencode
    yield from _iterencode_dict(o, _current_indent_level)
  File "/usr/local/lib/python3.12/json/encoder.py", line 406, in _iterencode_dict
    yield from chunks
  File "/usr/local/lib/python3.12/json/encoder.py", line 439, in _iterencode
    o = _default(o)
        ^^^^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
TypeError: Object of type int64 is not JSON serializable

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-a81253f38d684d75af543f137228e377.py", line 100, in <module>
    json.dump({"prediction": prediction}, file, ensure_ascii=False)
  File "/usr/local/lib/python3.12/json/__init__.py", line 179, in dump
    for chunk in iterable:
                 ^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 432, in _iterencode
    yield from _iterencode_dict(o, _current_indent_level)
  File "/usr/local/lib/python3.12/json/encoder.py", line 406, in _iterencode_dict
    yield from chunks
  File "/usr/local/lib/python3.12/json/encoder.py", line 439, in _iterencode
    o = _default(o)
        ^^^^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
TypeError: Object of type int64 is not JSON serializable

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Forecast weekly US influenza hospital admissions using a Seasonal Lag Model.

Improvement over the parent implementation:
The parent uses a naive persistence forecast (last value). Influenza data
exhibits strong autocorrelation at lag 1 (daily correlation) and lag 52
(seasonal annual cycle). This program uses Ridge Regression to predict
hospital admissions based on these two features:
1. Admissions from the previous week (Lag 1).
2. Admissions from the same week last year (Lag 52).

If the necessary historical data for feature engineering is missing,
it gracefully falls back to the parent strategy (last value).
"""

import json
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

# Configuration
HISTORY_PATH = Path("input/history.csv")
TASK_PATH = Path("input/task.json")
PREDICTION_PATH = Path("working/prediction.json")

# Load and parse history
with HISTORY_PATH.open(newline="", encoding="utf-8") as file:
    df = pd.read_csv(file)

# Parse dates
df["date"] = pd.to_datetime(df["date"])

# Load task configuration
with TASK_PATH.open(encoding="utf-8") as file:
    task = json.load(file)

# Extract dates
target_end_date = pd.to_datetime(task["target_end_date"])
issue_date = pd.to_datetime(task["issue_date"])
reference_date = pd.to_datetime(task["reference_date"])

# Identify dates needed for features
# We need the value for the week immediately before target_end_date (Lag 1)
date_lag_1 = target_end_date - pd.Timedelta(days=7)

# We need the value for the same week last year (Lag 52)
date_lag_52 = target_end_date - pd.Timedelta(weeks=52)


# Helper to find value for a specific date, or return None if missing
def get_value_for_date(date_target):
    row = df[df["date"] == date_target]
    if not row.empty:
        return row["admissions"].iloc[0]
    return None


val_lag_1 = get_value_for_date(date_lag_1)
val_lag_52 = get_value_for_date(date_lag_52)

# Strategy: Use Ridge Regression if we have both features
prediction = None

if val_lag_1 is not None and val_lag_52 is not None:
    # Prepare training features
    # We assume the seasonality holds across the full history provided
    df["lag_1"] = df["admissions"].shift(1)
    df["lag_52"] = df["admissions"].shift(52)

    # Drop rows with NaN features (insufficient history for that row)
    # We keep the last row as a potential fallback candidate, though we check logic below
    train_df = df.dropna(subset=["lag_1", "lag_52"])

    if not train_df.empty:
        X = train_df[["lag_1", "lag_52"]]
        y = train_df["admissions"]

        # Train Ridge Regression
        # random_state ensures deterministic results
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X, y)

        # Prepare prediction features
        X_pred = [[val_lag_1, val_lag_52]]
        prediction = model.predict(X_pred)[0]

# Fallback to parent implementation (Last Value) if:
# 1. Features are missing (history gap)
# 2. Model could not be trained (empty training set)
if prediction is None:
    # Parent strategy: last known admission count
    prediction = df["admissions"].iloc[-1]

# Ensure nonnegative constraint
prediction = max(0.0, prediction)

# Output
Path("working").mkdir(parents=True, exist_ok=True)
with PREDICTION_PATH.open("w", encoding="utf-8") as file:
    json.dump({"prediction": prediction}, file, ensure_ascii=False)
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
