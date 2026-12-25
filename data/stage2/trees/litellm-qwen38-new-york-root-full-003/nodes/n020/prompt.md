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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "The parent's 532.71 MAE is inflated because it applies the empirical seasonal analogue to all 35 origins, including the 28 short-lag (14-day) origins where the last observation is a far better predictor than last year's same week. The persistence baseline (MAE 370.46) confirms that recent observations dominate at 14-day lead. Dispatching to persistence when target_lag_days <= 28 should recover ~370 on those 28 origins while retaining the analogue's advantage on the 7 long-lag origins, yielding an overall MAE well below 532.", "implementation_instructions": "1. Read task.json to get target_end_date and history.csv. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: prediction = last observed admissions value (persistence). 4. If lag_days > 28: use the existing empirical analogue (find history row closest to target_end_date - 365 days; if within 21 days use that value, else fall back to sinusoid). 5. Clip to max(0, pred). Fallback: if history is empty, predict 0. No new inputs required beyond existing history.csv and task.json.", "rationale": "The persistence baseline (n000) achieves MAE 370.46, which is 162 points better than the parent (532.71). Since 28 of 35 origins have only a 14-day gap, the parent's analogue mechanism (looking ~365 days back) is likely degrading performance on the majority of origins by ignoring the highly informative last observation.", "title": "Lag-aware dispatch: persistence for short-lag, analogue for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals 55 (the last observed value on 2024-11-09), not approximately 178 from the 2023-11-25 analogue"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Empirical Seasonal Analogue for weekly NY influenza hospital admissions.

Mechanism: For long-lag origins where the target falls in peak flu season but
the last observation is in late spring, the actual observed value from the
same calendar week in the previous year captures the real seasonal amplitude
and is a more accurate seasonal reference than a parametric sinusoid fit.

Implementation:
1. Compute target_last_year = target_end_date - 365 days.
2. Find the history row with minimum |row_date - target_last_year|.
3. If min distance <= 21 days, use that row's admissions as the prediction.
4. If no row within 21 days (data gap), fall back to the sinusoid method:
   - >= 100 rows: two harmonics (5 params)
   - 52-99 rows: one harmonic (3 params)
   - < 52 rows: nearest observation to same week last year (no threshold)
5. Clip to max(0, pred).

Deviation from parent: The primary mechanism is now the empirical analogue
(same calendar week last year) rather than the sinusoid. The sinusoid is
retained only as a fallback for data gaps where no observation exists within
21 days of the target's one-year-prior date.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Parent's sinusoid method used as fallback when no close analogue exists."""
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
        # For very short histories, use nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        # Main mechanism: empirical seasonal analogue (same week last year)
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = (df["date"] - target_last_year).dt.days.values
        abs_days = np.abs(diffs)
        idx = int(np.argmin(abs_days))
        min_abs_days = int(abs_days[idx])

        if min_abs_days <= 21:
            # Close enough to use the empirical analogue directly
            pred = float(df["admissions"].values[idx])
        else:
            # No observation within 21 days of target_last_year; fall back to sinusoid
            y = df["admissions"].values.astype(float)
            pred = sinusoid_fallback(df["date"], y, target_end_date, n)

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
