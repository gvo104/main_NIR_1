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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "During the flu season ramp-up, weekly admissions follow an accelerating upward trend. Fitting an ordinary least-squares linear trend to the last 4–6 observations and extrapolating to the target date captures this momentum, producing a forecast above the last observed value. This should reduce MAE on short-lag origins in the rising phase of the season compared to both pure persistence and the annual analogue, because it uses the trajectory shape that both discard.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv; sort by date. 2. Compute target_lag_days = (target_end_date - last_date).days. 3. If target_lag_days <= 14 and len(df) >= 4: take the last min(6, len(df)) rows. Let x = 0,1,...,n-1 (integer week indices) and y = corresponding admissions. Fit y = a + b*x via numpy.polyfit(x, y, 1). Compute x_target = n-1 + round(target_lag_days / 7). prediction = a + b * x_target. If prediction < 0, set prediction = 0.0. 4. If target_lag_days > 14: use the parent's annual-analogue logic (closest date to target_end_date - 364; fallback to median if fewer than 55 rows). 5. Fallback: if len(df) < 4, use the last observed value. If the fitted slope b < 0 (declining trend), fall back to the last observed value to avoid extrapolating a decrease into a potentially still-declining future. 6. Write {'prediction': prediction} to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last six observations (287, 261, 548, 1070, 1440, 2516) show a clear positive and accelerating trend, indicating the system is in a growth phase where the next value is expected to exceed the last observed value of 2516.", "title": "Short-term linear trend extrapolation for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "prediction is strictly greater than 2516.0 because the OLS slope over the last 6 observations is positive (~434/week) and extrapolation 2 weeks forward yields approximately 2975"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.

Mechanism: The admissions value at the same calendar position last year
(target_end_date - 364 days) is used as the point forecast. This leverages
the strong annual seasonality in flu hospital admissions.

Applicability: Most reliable in the long_lag regime where no recent momentum
data exists. Serves as a sanity anchor in the short_lag regime.

Fallback: If history has fewer than 55 rows, use the median of all observations
as a flat seasonal estimate. Otherwise, always select the observation whose date
is closest to target_minus_52 (covers the ±14-day and beyond cases uniformly).
"""

import json
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows < 55:
        # Fallback: insufficient history for a same-period-last-year match
        prediction = float(df["admissions"].median())
    else:
        # Main mechanism: annual analogue at 364-day (52-week) offset
        target_minus_52 = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to target_minus_52
        date_diffs = (df["date"] - target_minus_52).abs()
        idx = date_diffs.idxmin()
        prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, prediction)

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
