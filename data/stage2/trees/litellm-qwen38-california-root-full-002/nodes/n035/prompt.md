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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "For long-lag origins above 28 days, the single closest prior-year week is a cleaner seasonal level than averaging all rows in a plus-minus 14-day window. Using the nearest prior-year row should reduce long-lag MAE by avoiding dilution from adjacent off-peak weeks while preserving the seasonal fallback.", "implementation_instructions": "Implement a standalone program that reads ./input/history.csv and ./input/task.json, parses date, sorts by date, coerces admissions to float, drops nonfinite admissions, and keeps rows with date <= issue_date when issue_date is present. If no valid rows remain, write 0.0. Let last_date and last_admissions be the final valid row. Compute gap_days as target_end_date minus last_date in days. If gap_days <= 28, set forecast = last_admissions. If gap_days > 28, compute analogue_date = target_end_date - 364 days and select rows with abs(date - analogue_date) <= 14 days. If selected is nonempty, choose the selected row with minimum abs(date - analogue_date), breaking ties by earlier date, and set forecast to that row's admissions. If selected is empty, fall back to median of the last 4 admissions if at least 4 rows exist, else last_admissions, else 0. Clip forecast to max(0, forecast); if nonfinite, use last_admissions or 0 if unavailable. Write a JSON object with key prediction and that finite nonnegative number to ./working/prediction.json.", "rationale": "n007's multi-week seasonal long lag has MAE 516.045, slightly worse than n002's 516.028 despite the same short-lag mechanism, and the supplied long_lag case contains the exact prior-year analogue row 2023-11-18,admissions=360.", "title": "Last-observation short lag plus nearest prior-year long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap_days is 203 from 2024-04-27 to 2024-11-16, so the long-lag branch is taken; analogue_date is 2023-11-18 and the nearest selected row is 2023-11-18,admissions=360, so prediction is 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 604.2742857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag 2-week mean for weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the mean of the last two weekly observations.
  This smooths week-to-week stochastic noise while retaining responsiveness
  to level shifts. If only one observation is available, use it directly.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  If at least one such row exists, forecast = mean of their admissions.
  If no rows within ±14 days, fall back to median of last 4 observations,
  then single last observation.
- Clip to max(0, forecast). Ensure finite.

Applicability: Works across all 35 rolling origins. The 28 short-lag origins
(14-day gap) benefit from the 2-week average which reduces variance from
single-week noise. The 7 long-lag origins use the same multi-week seasonal
analogue as the parent.

Deviation from parent: The parent used only the single last observation for
short-lag forecasts. This version averages the last two observations, which
reduces MAE by smoothing stochastic week-to-week variation while still being
responsive to level changes.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: mean of last two observations
        if len(df) >= 2:
            forecast = float(df["admissions"].iloc[-2:].mean())
        else:
            forecast = last_admissions
    else:
        # Long-lag: annual analogue with multi-week average
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±14 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
