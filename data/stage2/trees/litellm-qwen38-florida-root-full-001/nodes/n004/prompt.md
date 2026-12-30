# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "On short-lag origins (target_lag_days ≤ 14), the most recent observation is a stronger 1-week-ahead predictor than the annual analogue because flu admissions have strong week-to-week autocorrelation. On long-lag origins (target_lag_days > 14), the annual analogue remains the best signal since recent data is 4–5 months stale and in a different seasonal position. Expected effect: recover persistence-level accuracy on 28/35 short-lag origins while retaining the analogue's advantage on 7/35 long-lag origins, yielding MAE well below the parent's 667.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort by date. 2. Compute target_lag_days = (target_end_date - df['date'].iloc[-1]).days. 3. If target_lag_days <= 14: prediction = float(df['admissions'].iloc[-1]) (most recent observation). 4. Else (long-lag): compute analogue_date = target_end_date - Timedelta(days=364); find the row with minimum absolute date difference to analogue_date; prediction = that row's admissions value. 5. Fallback: if len(df) < 53 and target_lag_days > 14, use float(df['admissions'].median()). 6. Safety: if prediction is not finite or < 0, use median. 7. Write {'prediction': prediction} to ./working/prediction.json. Required inputs: task.json (target_end_date), history.csv (date, admissions). No external data needed.", "rationale": "The parent (annual analogue, MAE 667.29) regressed sharply from the persistence baseline (MAE 407.74) despite using a valid seasonal mechanism. Since 28 of 35 validation origins have only a 14-day gap between the last observation and the target, the parent's uniform application of the 364-day lookback is the likely source of the regression: on those origins, a one-week-old observation is more informative than a one-year-old analogue.", "title": "Lag-adaptive persistence/analogue switch", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days = (2024-11-23 − 2024-11-09) = 14 ≤ 14, so the short-lag branch activates and forecast equals the most recent observation: 347."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 667.2857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue forecast for weekly Florida influenza hospital admissions.

Mechanism: The primary signal is the admissions value at the same calendar
period one year prior (target_end_date - 364 days, preserving day-of-week).
This captures the strong annual seasonality of flu admissions (Dec-Jan peaks,
Jul-Aug troughs).

Applicability: Works in both short-lag and long-lag regimes. In long-lag
where recent data is stale, the seasonal position from last year is the
dominant signal.

Fallbacks:
- If history has fewer than 53 rows, use the median of all observations.
- If no row is within 14 days of the analogue date, use the row with
  minimum absolute date difference (same operation, explicitly stated).

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows < 53:
        # Fallback: insufficient history, use median
        prediction = float(df["admissions"].median())
    else:
        # Compute analogue date: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row in history with date closest to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = int(date_diffs.idxmin())
        min_diff = date_diffs.loc[min_diff_idx]

        # Whether within 14 days or not, use the closest row
        # (step 4 and step 5 of the direction both resolve to the nearest row)
        prediction = float(df.loc[min_diff_idx, "admissions"])

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
