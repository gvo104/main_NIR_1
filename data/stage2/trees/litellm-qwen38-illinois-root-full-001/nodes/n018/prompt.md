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

sample_id: n018. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d000", "hypothesis": "The parent's seasonal ratio is useful when the last observation is recent but can be hazardous when the latest observation is many weeks old because the 52-week-before-last-obs denominator is from a different seasonal phase. Gating the ratio to short gaps and using the unscaled prior-year target-week value for long gaps should reduce large errors on the 161-203 day origins while preserving the parent's short-lag mechanism.", "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date, and ./input/history.csv for date,admissions. Sort by date and keep only date <= issue_date. If empty, write prediction 0. Let d_last/y_last be the last row. Compute gap_days = (target_end_date - d_last).days. Define find_value(target, tol_days=3) to return the exact or nearest admission within 3 days, else None. Compute y_target_prior = find_value(target_end_date - 364 days) and y_last_prior = find_value(d_last - 364 days). If gap_days <= 28: if y_target_prior is not None, then if y_last_prior is not None and y_last_prior > 0 set prediction = y_target_prior * y_last / y_last_prior, otherwise set prediction = y_target_prior; else set prediction = y_last. If gap_days > 28: if y_target_prior is not None set prediction = y_target_prior, otherwise set prediction = y_last. Fallbacks: missing seasonal counterpart uses the other available estimate; zero or missing y_last_prior disables the ratio; empty history or nonfinite negative result becomes 0. Write one finite nonnegative number to ./working/prediction.json.", "rationale": "In the supplied long_lag case, the last observation is 2024-04-27 with 86 admissions, the target is 2024-11-16, the prior-year target-week value at 2023-11-18 is 72, and the prior-year last-observation counterpart at 2023-04-29 is 19. The parent would compute 72 * 86 / 19 = 325.26, whereas the two calendar anchors are 72 and 86.", "title": "Lag-gated 52-week seasonal ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap_days = 203, which is greater than 28, so the method takes the long-gap branch and outputs the prior-year target-week value 72 from 2023-11-18, not 72*86/19 = 325.26."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
