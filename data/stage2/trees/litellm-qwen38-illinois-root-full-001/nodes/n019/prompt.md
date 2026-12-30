# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "For the 28 origins with a 14-day gap, the parent discards the recent week-to-week slope. A short linear trend fitted to the last up to three weekly observations and projected to target_end_date can capture early-season acceleration, while stale origins fall back to the prior-year same-week value as a stable seasonal anchor.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv, keep date <= issue_date, and sort. Let d_last be the last observation date and target = target_end_date. Compute gap_days = (target - d_last).days and x_target = gap_days / 7. If gap_days <= 28: select the last up to 3 rows; if fewer than 2 rows, the date span is zero, or the OLS denominator sum((x - xbar)^2) is zero, go to fallback. Otherwise set x_i = (date_i - d_last).days / 7 and fit an ordinary least squares line y_i = a + b*x_i using only these historical points. The fitted features are past weekly admissions and past calendar dates only; x_target uses task.json and no future observations. Set prediction = a + b*x_target. If prediction is nonfinite or negative, go to fallback. Fallback and long-gap branch: compute y_target_prior = find_value(target - 364 days, tol_days=3); if y_target_prior is not None set prediction = y_target_prior, otherwise set prediction to the last observed value, or 0 if no history. Clamp to nonnegative finite. Write ./working/prediction.json with one number.", "rationale": "The supplied short_lag recent rows show 2024-10-26=12, 2024-11-02=27, and 2024-11-09=34, a positive weekly slope, and target_end_date 2024-11-23 is exactly two weeks after the last observation, so a calendar-aligned trend forecast is directly supported by released inputs.", "title": "Short-lag linear momentum with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "gap_days = 14 <= 28, so the OLS branch uses x=-2,-1,0 with y=12,27,34; the fitted line has slope 11 per week and intercept 35.333, and x_target=2 gives prediction 57.33."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 308.4973067854108. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
52-week seasonal ratio forecast for weekly Illinois influenza hospital admissions.

Mechanism: Uses the value from the same week last year (target_end_date - 364 days)
as the base seasonal estimate, scaled by the ratio of the current last observation
to its own 52-week counterpart. This captures both the seasonal pattern and the
current intensity level.

Formula:
  Let t = target_end_date, d_last = last observation date, y_last = admissions[d_last]
  y_t364 = admissions at t-364 (nearest within 3 days if exact missing)
  y_dlast364 = admissions at d_last-364 (nearest within 3 days if exact missing)

  If y_t364 exists:
    If y_dlast364 exists and > 0: pred = y_t364 * y_last / y_dlast364
    Else: pred = y_t364
  Else:
    pred = y_last (or 0 if no history)

Applicability: Best when last year's data is available in the history and the
season is building (short-lag origins) or when the stale spring observation is
repeated across long-lag targets. Falls back to last observation when no
seasonal counterpart exists.

Deviation from parent: Replaces the naive last-observation baseline with a
seasonal ratio that leverages the strong annual periodicity of flu admissions.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Build date-to-admissions map and list of dates
    date_map = dict(zip(df["date"], df["admissions"]))
    dates = df["date"].tolist()

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Function to find value at a target date with 3-day tolerance
    def find_value(target_date, tol_days=3):
        """Find admissions value at target_date, allowing up to tol_days drift."""
        # Exact match first
        if target_date in date_map:
            return float(date_map[target_date])
        # Nearest within tolerance
        best_date = None
        best_diff = tol_days + 1
        for d in dates:
            diff = abs((d - target_date).days)
            if diff < best_diff:
                best_diff = diff
                best_date = d
        if best_date is not None and best_diff <= tol_days:
            return float(date_map[best_date])
        return None

    # Compute t - 364 (52 weeks before target)
    t_364 = target_end_date - pd.Timedelta(days=364)
    y_t364 = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_dlast364 = find_value(dlast_364)

    # Apply the seasonal ratio logic
    if y_t364 is not None:
        if y_dlast364 is not None and y_dlast364 > 0:
            prediction = y_t364 * y_last / y_dlast364
        else:
            # y_dlast364 is 0 or missing; use seasonal value unscaled
            prediction = y_t364
    else:
        # No seasonal counterpart for target; fall back to last observation
        prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
