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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "The raw annual analogue assumes this year's flu intensity at a given calendar position equals last year's. Scaling the analogue by a damped ratio of this year's recent level to last year's same-period level captures year-to-year intensity shifts. Expected effect: improves forecast accuracy in both lag regimes by adjusting for whether the current season is running stronger or weaker than the prior year, without the aggressive scaling that a raw ratio might introduce.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort by date. 2. If len(df) < 53: prediction = median; write and exit. 3. Compute analogue_date = target_end_date − 364 days. Find closest row → analogue_value. 4. Compute recent_mean = mean of the last 4 admissions values (or all if fewer than 4). 5. Compute ref_date = df['date'].iloc[-1] − 364 days. Find the 4 rows in history with dates closest to ref_date; compute baseline_mean = their mean. 6. If baseline_mean > 0: ratio = recent_mean / baseline_mean; damped_ratio = 0.5 + 0.5 * ratio; prediction = max(0.0, analogue_value * damped_ratio). 7. Else (baseline_mean == 0 or no rows found near ref_date): prediction = analogue_value (fallback to raw analogue). 8. Safety: if not finite or < 0, use median. 9. Write {'prediction': prediction} to ./working/prediction.json. Required inputs: task.json, history.csv. No external data.", "rationale": "The parent's annual analogue (MAE 667.29) uses a single point from last year without any adjustment for the current season's trajectory. In the long_lag fixed input, the last 4 observations (April 2024) average 287.75, while the prior April (2023-04-29) shows only 137, indicating this year's season is running substantially stronger. A raw analogue of 652 for mid-November 2024 likely underestimates the true value.", "title": "Damped ratio-scaled annual analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"], "expected": "Analogue date = 2024-11-16 − 364d = 2023-11-18 resolves to 652 (calendar_rows). recent_mean = mean(314,328,243,266) = 287.75. ref_date = 2024-04-27 − 364d ≈ 2023-04-28; the 4 nearest rows include 2023-04-29 (137). Since baseline_mean < recent_mean, damped_ratio > 1, so forecast > 652 (ratio-scaled branch taken, not fallback)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
