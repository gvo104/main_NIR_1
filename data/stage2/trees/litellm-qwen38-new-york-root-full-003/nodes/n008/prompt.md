# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "For origins where the last observation is within 21 days of the target (28 of 35 origins), the current level is the dominant predictor. The sinusoid ignores recent values entirely, producing forecasts based on a smoothed annual curve that can be far from the actual current level. A recency-weighted average of the last 4 weeks will track the current epidemic state and should substantially reduce MAE on these origins.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. If gap_days <= 21: take the last min(4, n) observations. Assign weights [1.0, 0.7, 0.5, 0.3] from most recent to oldest (pad with 0 if fewer than 4). Compute weighted average = sum(w_i * y_i) / sum(w_i). 4. If gap_days > 21: fall back to empirical seasonal analogue (find row closest to target_end_date - 365 days within ±21 days; if none found, use the parent's sinusoid). 5. Clip prediction to max(0, pred). 6. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if n < 2, predict 0. If gap > 21 and no seasonal match found, use parent's sinusoid logic.", "rationale": "In the short_lag fixed input, the last 6 weeks show values 7, 0, 5, 7, 15, 55 — a recent uptick from near-zero baseline. The sinusoid fitted over 111 rows spanning two flu seasons would produce a value based on the averaged annual curve at day-of-year 327, which is unlikely to match the current level of ~55. The persistence baseline (MAE 370) already outperforms the sinusoid (MAE 647), confirming that recent level is a stronger signal than the fitted seasonal shape for short-lag origins.", "title": "Recency-weighted level for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction should be in range [15, 55], reflecting the recent low-to-moderate level (last 3 values: 55, 15, 7), rather than the sinusoid's fitted annual curve value at day-of-year 327."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 647.3364758725718. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Two-Harmonic Seasonal Sinusoid for weekly NY influenza hospital admissions.

Mechanism: Fit a parametric seasonal curve using Fourier harmonics via least squares.
- >= 100 rows: two harmonics (5 parameters: intercept, sin1, cos1, sin2, cos2)
- 52-99 rows: one harmonic (3 parameters: intercept, sin1, cos1)
- < 52 rows: annual analogue (nearest observation to same week last year)

The model captures the annual influenza seasonality (winter peak, summer trough)
and can predict any target date regardless of data gap length.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Compute day-of-year for each history date
    doy = df["date"].dt.dayofyear.values.astype(float)
    y = df["admissions"].values.astype(float)

    # Target day of year
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        # Two harmonics: 5 parameters (intercept, sin1, cos1, sin2, cos2)
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        # One harmonic: 3 parameters (intercept, sin1, cos1)
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        # Annual analogue: nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((df["date"] - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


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
