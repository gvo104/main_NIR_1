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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "Simple exponential smoothing (alpha=0.5) produces a level estimate that is a weighted average of recent observations with geometrically decaying weights. For short-lag origins, this level is more robust than the raw last value because it partially absorbs single-week noise while remaining responsive to the current trend. Expected to reduce MAE on the 28 short-lag origins by lowering the variance of the forecast without sacrificing trend responsiveness.", "implementation_instructions": "1. Read history.csv and task.json as in the parent.\n2. Parse dates and admissions, sort by date, drop non-finite rows.\n3. Compute gap = (target_end_date - last_observed_date).days.\n4. If gap > 28: forecast = last observed value (persistence; the seasonal anchor is unreliable for long lags as shown by the parent's degraded performance).\n5. If gap <= 28:\n   a. Set alpha = 0.5.\n   b. Initialize S = admissions[0].\n   c. For each subsequent observation y_t: S = alpha * y_t + (1 - alpha) * S.\n   d. forecast = S (the level at the last observation).\n6. Clip forecast to max(0, forecast). Ensure finite.\n7. Write to ./working/prediction.json.\nFallback: if history has 0 rows, output 0.0. If history has 1 row, output that value. If all admissions are NaN, output 0.0.", "rationale": "The parent uses the raw last observed value for short lags. In the short_lag case, the last value (347) is a sharp spike relative to the preceding weeks (101, 113, 135). A smoothed level would be approximately 220-225, which is a more central estimate of the current level and less sensitive to a single anomalous week. Since the parent already achieves good performance on short lags, even a small reduction in forecast variance should lower overall MAE.", "title": "Exponential smoothing level for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The forecast should be strictly less than the last observed value (347 on 2024-11-09) and strictly greater than 0, approximately in the range 200-250, because exponential smoothing with alpha=0.5 incorporates the lower preceding values (101, 113, 135) into the level estimate."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-aware hybrid forecast for weekly Florida influenza hospital admissions.

Mechanism: A discrete switch on the staleness gap (days between the last
observed date and target_end_date):
  - If gap <= 28 days: use the last observed value (persistence), because the
    current season's trajectory is captured by recent data.
  - If gap > 28 days: use the nearest prior-year seasonal anchor
    (target_end_date - 365 days), because the last observation is months stale
    and the seasonal pattern is the stronger signal.

Applicability: This hybrid recovers the persistence baseline's accuracy on the
28 short-lag origins (14-day gap) while retaining the seasonal benefit on the
7 long-lag origins (161-203 day gap), reducing overall MAE below the parent's
uniform seasonal anchor (MAE 667.29).

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Seasonal anchor: nearest prior-year value
                candidate = target_end_date - pd.Timedelta(days=365)
                distances = (df["date"] - candidate).abs()
                min_dist = distances.min()
                candidates = df[distances == min_dist]
                # Break ties by earlier date
                best_row = candidates.sort_values("date").iloc[0]
                prediction = float(best_row["admissions"])

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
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
