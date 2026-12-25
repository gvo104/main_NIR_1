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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "For long-lag origins (7 of 35, gaps 161-203 days), the target falls in peak flu season while the last observation is in late spring. A fitted sinusoid averages amplitude over all years in the training window, but flu season intensity varies dramatically year-to-year. The actual observed value from the same calendar week in the previous year captures the real seasonal amplitude and is a more accurate seasonal reference than a parametric fit.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute target_last_year = target_end_date - pd.Timedelta(days=365). 3. For each row in history, compute abs_days = |row_date - target_last_year|.days. 4. Find the row with minimum abs_days. If min abs_days <= 21, use that row's admissions value as the prediction. 5. If no row within 21 days of target_last_year exists (e.g., data gap), fall back to the parent's sinusoid method (two harmonics if n>=100, one harmonic if n>=52, nearest annual analogue if n<52). 6. Clip to max(0, pred). 7. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if history is empty, predict 0. If no seasonal match within 21 days, use sinusoid.", "rationale": "In the long_lag fixed input, the target is 2024-11-16 and the calendar row for 2023-11-18 shows 123 admissions. The sinusoid fitted over 83 rows (Oct 2022 - Apr 2024) would produce a smoothed estimate at day-of-year 320 that reflects the average of the 2022-2023 and 2023-2024 November peaks, not the specific 2023-2024 season's amplitude. The empirical analogue uses the actual 123 from 2023-11-18, which is the true seasonal reference for that week.", "title": "Empirical seasonal analogue (same week last year)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Prediction should equal 123 (the admissions value at 2023-11-18, which is 2 days from the 365-day-prior target date 2023-11-16), not the sinusoid's smoothed annual curve value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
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
