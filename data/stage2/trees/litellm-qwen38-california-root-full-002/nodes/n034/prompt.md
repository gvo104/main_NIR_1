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

sample_id: n034. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d000", "hypothesis": "At the 14-day short-lag origins, the most recent released week better captures the current admissions level than an equal 2-week mean, especially during rapid seasonal rises. Reverting the short-lag branch to the last observation should remove the 2-week-mean regression and recover ancestor-level MAE near 516.", "implementation_instructions": "Implement a standalone program that reads ./input/history.csv and ./input/task.json, parses date, sorts by date, coerces admissions to float, drops nonfinite admissions, and keeps rows with date <= issue_date when issue_date is present. If no valid rows remain, write 0.0. Let last_date and last_admissions be the final valid row. Compute gap_days as target_end_date minus last_date in days. If gap_days <= 28, set forecast = last_admissions. If gap_days > 28, keep the parent long-lag logic: analogue_date = target_end_date - 364 days; select rows with abs(date - analogue_date) <= 14 days; if selected count > 0, forecast = mean of selected admissions, otherwise use median of the last 4 admissions if at least 4 rows exist, else last_admissions. Clip forecast to max(0, forecast); if nonfinite, use last_admissions or 0 if unavailable. Write a JSON object with key prediction and that finite nonnegative number to ./working/prediction.json.", "rationale": "The ancestor path shows n002 MAE 516.028 and n007 MAE 516.045 with last-observation short lag, while n016, which changed short lag to the mean of the last two rows, has MAE 604.274.", "title": "Restore last-observation short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "gap_days is 14 from 2024-11-09 to 2024-11-23, so the short-lag branch is taken and prediction is 142 from the row 2024-11-09,admissions=142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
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
