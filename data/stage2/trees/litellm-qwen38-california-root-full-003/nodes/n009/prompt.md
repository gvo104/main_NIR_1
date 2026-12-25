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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "Holt-Winters jointly estimates level, trend, and 52-week seasonal components via local exponential smoothing. Unlike the harmonic model's global sinusoid, it adapts the seasonal shape to recent history and does not extrapolate a linear trend far beyond the data. For short-lag origins the level component tracks recent values closely; for long-lag origins the seasonal component provides the November peak adjustment while the level reflects the most recent observed state. Expected MAE improvement over the harmonic parent because the method avoids trend extrapolation bias and captures year-to-year seasonal variation.", "implementation_instructions": "1. Read history.csv, sort by date, extract dates and admissions as y. 2. Compute target_lag_weeks = (target_end_date - last_date).days / 7. 3. Use statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'. 4. Fit on y. 5. Forecast horizon = round(target_lag_weeks) steps ahead (minimum 1). 6. forecast = fitted.forecast(horizon)[-1]. 7. Clip to max(0, forecast). 8. Fallback: if fitting fails (insufficient data < 2*52 rows, or convergence error), fall back to seasonal naive: find observation closest to target_end_date - 364 days; if none within 21 days, use overall mean of y. 9. Ensure determinism: set random_state where applicable, use fixed parameters. 10. Write to ./working/prediction.json.", "rationale": "The harmonic parent assumes a fixed sinusoidal shape fitted over all available data, which cannot adapt to shifting flu-season peaks or intensity changes. The long_lag case shows the last observation (2024-04-27, value 151) is from April while the target is November (2024-11-16); last year's November was 360. Holt-Winters would use the fitted seasonal component for November (learned from prior November observations like 360) added to the current level estimate, naturally producing a forecast in the hundreds rather than extrapolating a trend from April data.", "title": "Holt-Winters additive seasonal exponential smoothing (period=52)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"], "expected": "The model fits on 83 rows of history ending 2024-04-27 and forecasts 29 weeks ahead to 2024-11-16. The seasonal component for late November (learned from 2023-11-18=360 and other November data) should push the forecast well above the April level of ~151; expected forecast is positive and in the range 200-600, reflecting the seasonal peak."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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
