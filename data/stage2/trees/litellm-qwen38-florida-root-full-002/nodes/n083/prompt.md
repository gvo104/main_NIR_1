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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "For gap >28 origins, adding the offset between the latest current-season value and its 52-week-lagged counterpart to the prior-year target should reduce MAE when both bridge rows exist, because it uses the current season's level change that the parent's unweighted month+week-of-month average discards. It changes the long branch that currently repeats n008.", "implementation_instructions": "Read task.json and history.csv; sort by date and keep only rows <= issue_date. If empty write 0. Let last_date/last_val be final row and gap=(target_end_date-last_date).days. Define analog(d) as row nearest to d-364 days within 7 days, tie-break earlier date. If gap <=28, keep parent persistence. If gap >28, set tp=analog(target_end_date) and ap=analog(last_date). If both exist, prediction=tp-admissions+(last_val-ap-admissions). Else if tp exists, prediction=tp-admissions. Else use parent month+week-of-month mean for target month and ceil(day/7), falling back to overall mean. If no history, 0. Clip negative to 0 and replace nonfinite with the most specific available fallback. No division is used.", "rationale": "long_lag provides 2023-11-18=652, 2024-04-27=266, and 2023-04-29=137, giving current-season offset 266-137=129 and a prior-year target available for the November target.", "title": "Long-lag seasonal bridge with current-season offset", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "gap=203 uses the long bridge; analog(target) is 2023-11-18=652 and analog(last_date) is 2023-04-29=137, so prediction=652+(266-137)=781."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 403.2857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year month+week-of-month average for long lag (n019-d000).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28: compute M = target_end_date.month, W = ceil(target_end_date.day / 7).
  Find all history rows where month == M and week_of_month == W.
  If any exist, prediction = mean of their admissions (multi-year seasonal average).
  If no matches, prediction = mean of all history admissions.
- If history is empty, output 0.0.
- Ensure prediction is finite and nonnegative.

Rationale: Averaging across multiple years for the same calendar position (month +
week-of-month) reduces variance from year-to-year flu intensity fluctuations compared
to selecting a single same-week-last-year observation. This reverts to n008's long-lag
mechanism which achieved MAE 403.29 vs n019's 416.54.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation's admissions value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: multi-year month + week-of-month average
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and wom columns
        df["month"] = df["date"].dt.month
        df["wom"] = df["date"].dt.day.apply(week_of_month)

        # Find all rows matching the target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            prediction = float(matches["admissions"].mean())
        else:
            # Fallback: overall mean of available history
            prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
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
