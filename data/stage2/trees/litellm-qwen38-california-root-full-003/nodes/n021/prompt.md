# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "For long-lag origins (161-203 days) where n < 104 and HW cannot be fit, the parent's fallback uses a single observation closest to target-364d. With 83 rows spanning ~1.6 seasons, observations from the same calendar period in multiple years are available. A recency-weighted average across years reduces variance from a single noisy observation and captures inter-year level shifts.", "implementation_instructions": "1. Read history.csv and task.json. Compute target_end_date. 2. For each year offset k = 1, 2, 3: compute anchor_date = target_end_date - k*364 days. Find all observations within ±21 days of anchor_date. For each, record (value, k). 3. If no observations found in any year: prediction = mean(y). 4. Otherwise: compute weights w_k = exp(-0.5 * k) for each found observation. prediction = sum(value * w_k) / sum(w_k). 5. Clip to max(0, prediction). Fallback: if computation fails, use the single closest observation to target-364d (parent behavior), else mean(y). This path is used when n < 104 (HW not applicable) or when HW fails.", "rationale": "In the long_lag fixed input (83 rows, 2022-10-01 to 2024-04-27), the target is 2024-11-16. The parent's fallback finds 2023-11-18=360. But the history also contains November 2022 data (around row 6-7, ~6 weeks after 2022-10-01). Using both years with exponential decay weighting (weight = exp(-0.5*k) for year offset k) gives a more stable estimate than a single point.", "title": "Recency-weighted multi-year seasonal lookup for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "prediction is a recency-weighted average of the 2023-11-18 value (360, weight exp(-0.5)) and the November 2022 value (weight exp(-1.0)), so prediction is strictly between the two November values and closer to 360 than to the 2022 value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 436.27131634148066. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt-Winters additive seasonal exponential smoothing (period=52) for weekly
California influenza hospital admissions forecasting.

Model: Exponential smoothing with additive damped trend and additive 52-week
seasonal components. Uses statsmodels.tsa.holtwinters.ExponentialSmoothing
with initialization_method='estimated' and damped_trend=True.

Applicability:
- For histories with >= 104 rows (2 full seasons): fits Holt-Winters with
  damped trend and forecasts target_lag_weeks steps ahead.
- For histories with < 104 rows: falls back to seasonal naive (closest
  observation to target_end_date - 364 days; if none within 21 days, uses
  overall mean).

The damped trend prevents linear extrapolation bias for long-lag origins.
The seasonal component adapts to recent history and captures year-to-year
variation in the flu season shape. For long-lag cases (e.g., April data
forecasting November), the seasonal component provides the appropriate
peak adjustment while the level reflects the most recent observed state.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

    prediction = None

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

    # Fallback: seasonal naive
    if prediction is None or not np.isfinite(prediction):
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        if date_diffs[idx] <= 21:
            prediction = float(y[idx])
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
