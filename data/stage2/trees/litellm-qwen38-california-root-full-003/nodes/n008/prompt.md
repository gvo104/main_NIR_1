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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The harmonic model's linear trend extrapolation is the primary source of error, especially for the 7 long-lag origins (161-203 days). For the 28 short-lag origins (14 days), the last observation is 1 week before target and is the best predictor. For long-lag origins, the same-week-last-year value is the best seasonal signal. Switching between these two simple estimators based on lag should reduce MAE substantially below both the baseline (525.77) and the harmonic parent (839.65).", "implementation_instructions": "1. Read task.json to get target_end_date and compute target_lag_days = (target_end_date - last_observed_date).days. 2. If target_lag_days <= 28: forecast = last observed admissions value (persistence). 3. If target_lag_days > 28: compute target_minus_52w = target_end_date - 364 days; find the row in history whose date is closest to target_minus_52w (by absolute day difference); forecast = that row's admissions value. 4. Clip forecast to max(0, forecast). 5. Fallback: if no row exists within 14 days of target_minus_52w (e.g., seasonal gap), use the mean of all observations from the same calendar month in the prior year; if that set is empty, use the overall mean of y. 6. Write prediction to ./working/prediction.json.", "rationale": "The validation origins split into two clear regimes: 28 origins with 14-day lag where the last observation is 1 week before target, and 7 origins with 161-203 day lag where the last observation is 5-30 weeks stale. The harmonic model treats all origins identically with a global trend+sinusoid fit, which extrapolates poorly in the long-lag regime and adds unnecessary variance in the short-lag regime where persistence is near-optimal.", "title": "Lag-adaptive: persistence for short lag, seasonal naive for long lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days=14 which is <=28, so the method takes the last observed value from 2024-11-09 which is 142; forecast equals 142"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 839.6479389901948. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza
hospital admissions forecasting.

Model: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
              + b4*sin(4*pi*t/52) + b5*cos(4*pi*t/52)
where t = (date - first_date).days / 7 (week index from first observation).

Applicability: Lag-agnostic; uses full history to infer seasonal phase at any
target date. Requires minimum 60 rows for OLS; falls back to seasonal naive
(closest same-phase observation from prior year) if fewer rows are available.
Forecast is clipped to be nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd
from numpy.linalg import lstsq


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

    first_date = dates[0]

    # Week index for each observation
    t = ((dates - first_date).days / 7.0).values

    # Week index for target
    t_target = (target_end_date - first_date).days / 7.0

    # Build design matrix: [1, t, sin(2pi*t/52), cos(2pi*t/52), sin(4pi*t/52), cos(4pi*t/52)]
    X = np.column_stack(
        [
            np.ones(n),
            t,
            np.sin(2.0 * np.pi * t / 52.0),
            np.cos(2.0 * np.pi * t / 52.0),
            np.sin(4.0 * np.pi * t / 52.0),
            np.cos(4.0 * np.pi * t / 52.0),
        ]
    )

    if n >= 60:
        # OLS via least squares
        coeffs, _, _, _ = lstsq(X, y, rcond=None)

        # Target design row
        x_target = np.array(
            [
                1.0,
                t_target,
                np.sin(2.0 * np.pi * t_target / 52.0),
                np.cos(2.0 * np.pi * t_target / 52.0),
                np.sin(4.0 * np.pi * t_target / 52.0),
                np.cos(4.0 * np.pi * t_target / 52.0),
            ]
        )

        prediction = float(x_target @ coeffs)
    else:
        # Seasonal naive fallback: use observation closest to same phase 52 weeks prior
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        prediction = float(y[idx])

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
