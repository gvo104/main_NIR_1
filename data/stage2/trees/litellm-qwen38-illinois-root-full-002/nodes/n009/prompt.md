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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "A direct year-over-year analogue (value at the same calendar position 52 weeks prior) scaled by the ratio of recent activity to last year's activity at that position captures both seasonal position and year-over-year intensity change. Unlike HW, it does not fit a smooth seasonal curve from <3 cycles; it uses the actual observed value at the matching date. For short-lag this anchors to last year's same-week value adjusted for momentum; for long-lag it provides a grounded estimate of next year's flu peak.", "implementation_instructions": "1. Load history.csv as a date-indexed float series. Load task.json for target_end_date. 2. Compute analogue_date = target_end_date − 364 days (exactly 52 weeks). 3. Find the observation with date closest to analogue_date; call its value A. If no observation exists within ±7 days of analogue_date, fall back to the annual analogue (closest to target−365d). 4. Compute recent_mean = mean of the last 4 observations in the series. 5. Compute base_mean = mean of the 4 observations ending at (or closest to) the analogue date. If any of those 4 are missing, use the available ones; if fewer than 2 are available or base_mean is 0, set ratio = 1.0. 6. ratio = recent_mean / base_mean. prediction = A × ratio. 7. Fallback: if len(series) < 52, use the annual analogue (closest to target−365d) directly. If prediction is non-finite or negative, clip to 0. 8. Write to ./working/prediction.json.", "rationale": "The HW model's 52-week seasonal component is estimated from only 1.6–2.6 full cycles, making it noisy and biased. The short_lag calendar_rows show 2023-11-25=102 and 2023-11-11=54, confirming a strong seasonal peak that a fitted curve would smooth incorrectly. A direct analogue preserves the actual seasonal shape.", "title": "Seasonal naive with multiplicative level adjustment", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "52-week-prior date 2023-11-18 exists in history with value 72; the seasonal-naive branch is taken (83 rows ≥ 52, analogue found). Prediction = 72 × (mean of last 4 obs / mean of 4 obs ending at 2023-11-18), which is positive and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
