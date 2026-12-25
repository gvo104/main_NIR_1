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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "For long-lag origins (161-203 day gaps, 7 of 35), uniform averaging within the ±14-day window gives equal weight to observations at the window edge as to those near the center. Exponential decay weighting (tau=7 days) concentrates weight on the closest observations to the one-year-prior date, reducing variance from edge-of-window noise and yielding a more accurate peak-season estimate.", "implementation_instructions": "1. Read task.json and history.csv as in the parent.\n2. Compute lag_days = (target_end_date - last_obs_date).days.\n3. If lag_days > 28 (long-lag branch):\n   a. target_last_year = target_end_date - 365 days.\n   b. Select all rows where |row_date - target_last_year| <= 21 days (slightly wider window to capture more candidates).\n   c. For each selected row, compute weight w_i = exp(-|d_i| / 7.0) where d_i = (row_date - target_last_year).days.\n   d. If at least 1 row selected: prediction = sum(w_i * y_i) / sum(w_i).\n   e. If no rows selected: fall back to sinusoid.\n4. If lag_days <= 28: use parent's short-lag branch (single nearest within 21 days, else sinusoid).\n5. Clip to max(0, prediction).\n\nRequired inputs: history.csv (date, admissions), task.json (target_end_date).\nFallback: if no rows within ±21 days of one-year-prior, use sinusoid. The wider ±21-day window with exponential weighting ensures that even with sparse data, the closest observation dominates.", "rationale": "The parent improved marginally (532.714 to 532.157) by moving from a single nearest observation to a uniform ±14-day window. In the long_lag fixed input, the calendar row 2023-11-18 (123) is only 2 days from the one-year-prior center (2023-11-16), while other rows in the window could be 10-14 days away. Exponential weighting with tau=7 gives the 2-day observation weight exp(-2/7)≈0.76 versus exp(-14/7)≈0.14 for an edge observation, better reflecting proximity relevance.", "title": "Exponentially weighted seasonal analogue for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Enters long-lag branch (lag_days=203). One-year-prior center is 2023-11-16. The calendar row 2023-11-18 (123) is 2 days from center, receiving weight exp(-2/7)≈0.76. Prediction is dominated by this value and will be close to 123, with minor adjustment from any other rows in the ±21-day window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.1571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Windowed Empirical Seasonal Analogue for weekly NY influenza hospital admissions.

Mechanism: For long-lag origins (lag_days > 28), instead of using the single
nearest observation to the one-year-prior date, we average all history rows
within ±14 days of (target_end_date - 365 days). This captures the seasonal
peak level more robustly by smoothing single-week noise while preserving the
seasonal signal.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days > 28 (long-lag branch):
   a. target_last_year = target_end_date - 365 days
   b. Select rows where |row_date - target_last_year| <= 14 days
   c. If >= 1 row in window: prediction = mean of their admissions
   d. If no rows: fall back to sinusoid
4. If lag_days <= 28 (short-lag branch): use parent's empirical analogue
   (nearest to target_last_year within 21 days, else sinusoid)
5. Clip to max(0, pred).

Deviation from parent: The long-lag branch now uses a ±14-day window average
instead of a single nearest observation, reducing variance from one-week
anomalies while preserving the seasonal amplitude.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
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
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days > 28:
            # Long-lag branch: windowed empirical analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            mask = abs_days <= 14

            if mask.any():
                pred = float(df["admissions"].values[mask].mean())
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)
        else:
            # Short-lag branch: parent's single nearest empirical analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            if min_abs_days <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    pred = max(0.0, pred)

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
