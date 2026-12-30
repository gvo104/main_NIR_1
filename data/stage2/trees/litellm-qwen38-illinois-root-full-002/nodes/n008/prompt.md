# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The 28 short-lag (14-day) origins dominate the MAE. For these, the last observation captures recent momentum better than a poorly-estimated 52-week seasonal curve (only 1.6–2.6 years of data). For the 7 long-lag origins (161–203 days), the annual analogue (closest observation to target−365d) is the most reliable signal since no model can extrapolate 23–29 weeks of flu dynamics. Routing by lag should beat both the persistence baseline (fixes long-lag) and the HW model (fixes short-lag).", "implementation_instructions": "1. Load history.csv as a date-indexed float series. Load task.json for target_end_date. 2. Compute lag_days = (target_end_date − last_obs_date).days. 3. If lag_days ≤ 30: prediction = last observation value (persistence). 4. Else: compute analogue_target = target_end_date − 365 days; find the observation with date closest to analogue_target using the series index; prediction = that value. 5. Fallback: if the series is empty, prediction = 0. If the nearest-index lookup fails (empty index), prediction = 0. 6. Clip to max(0, prediction). Write to ./working/prediction.json.", "rationale": "The persistence baseline (n000) achieves MAE 275.2 while the HW model achieves 450.6, indicating the HW seasonal component is net-negative. The short_lag case shows a strong recent uptrend (2→34 over 6 weeks) where persistence is natural; the long_lag case shows the last observation (86, 2024-04-27) is 203 days before target, making persistence useless there.", "title": "Lag-aware routing: persistence for short-lag, annual analogue for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days=14 ≤ 30, so the short-lag persistence branch is taken; prediction equals the last observation value 34 (from 2024-11-09)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 450.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt-Winters Additive Seasonal (period=52) for weekly Illinois influenza hospital admissions.

Mechanism: Fits an additive Holt-Winters model with 52-week seasonality to capture
both the annual seasonal shape and year-over-year level changes. For short-lag origins,
the model captures recent momentum via the level and trend components; for long-lag
origins, the seasonal component dominates, effectively reproducing the annual analogue
with a level adjustment from the fitted trend.

Fallback: If the model raises an exception or produces a non-finite/negative forecast,
falls back to the annual analogue (closest observation to target_end_date - 365 days).
If fewer than 52 observations are available, uses the annual analogue directly.

Deviations from plan: None material. The plan's steps computation and forecast
extraction are implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def annual_analogue(series, target_end_date):
    """Return the observation closest in date to (target_end_date - 365 days)."""
    target_analogue = target_end_date - pd.Timedelta(days=365)
    # Use get_indexer with 'nearest' to find the closest date
    idx = series.index.get_indexer([target_analogue], method="nearest")[0]
    if idx >= 0:
        return float(series.iloc[idx])
    # Fallback if index is empty (shouldn't happen)
    return 0.0


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    last_obs_date = series.index[-1]

    # Compute forecast horizon in weeks
    steps = round((target_end_date - last_obs_date).days / 7)

    if steps < 1:
        # Target is at or before last observation; use last value
        prediction = max(0.0, float(series.iloc[-1]))
    elif len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue
        prediction = annual_analogue(series, target_end_date)
    else:
        # Main mechanism: Holt-Winters additive seasonal
        try:
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            ).fit(optimized=True)

            # Get forecast for `steps` periods ahead
            fc = model.get_forecast(steps).predicted_mean
            prediction = float(fc.iloc[-1])

            if not np.isfinite(prediction) or prediction < 0:
                prediction = annual_analogue(series, target_end_date)
        except Exception:
            # Fallback to annual analogue on any model failure
            prediction = annual_analogue(series, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
