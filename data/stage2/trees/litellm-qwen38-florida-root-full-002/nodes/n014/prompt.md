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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "The 28 short-lag origins (14-day gap) are better forecast by the last observed value because the current season's trajectory is captured by recent data. The 7 long-lag origins (161–203 day gap) benefit from the prior-year seasonal anchor because the last observation is months stale. A discrete switch on the staleness gap should recover the persistence baseline's accuracy on short-lag origins while retaining the seasonal benefit on long-lag origins, reducing overall MAE well below the parent's 667.29.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json. Parse dates and coerce admissions to float. Sort by date, drop non-finite rows. 2. If history is empty, write prediction=0.0 and exit. 3. Compute last_date = max(date), last_value = admissions at last_date. 4. Compute gap = (target_end_date - last_date).days. 5. If gap <= 28: prediction = last_value. 6. If gap > 28: candidate = target_end_date - 365 days; find the history row whose date minimizes |date - candidate| (break ties by earlier date); prediction = that row's admissions. 7. Clip prediction to max(0, prediction). Ensure finite; if not, set to 0.0. 8. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "The persistence baseline (n002) achieves MAE 407.74 while the parent's uniform seasonal anchor achieves 667.29. Since 28 of 35 origins have a 14-day gap, the parent's uniform application of the seasonal anchor is clearly hurting the majority of origins where recency is the stronger signal.", "title": "Lag-aware hybrid: persistence for short-lag, seasonal anchor for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Gap is 14 days (2024-11-09 to 2024-11-23), which is <= 28, so the persistence branch is taken. Prediction equals 347.0 (the last observed value on 2024-11-09)."}}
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
#!/usr/bin/env python3
"""
Nearest prior-year weekly anchor forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the admissions value from the history date closest to
(target_end_date - 365 days). This exploits the strong annual seasonality in influenza
admissions, making the forecast depend on the target calendar position rather than
the recency of the last observation. This is particularly beneficial for origins
where the last released observation is months stale (long-lag regime, 161-203 days).

Applicability: Most effective when the target falls in a seasonally active period
(October-April for Florida influenza). For short-lag origins, the prior-year value
still provides a strong seasonal anchor aligned to the target week. If no usable
history exists, falls back to 0.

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
            # Compute candidate date: target - 365 days
            candidate = target_end_date - pd.Timedelta(days=365)

            # Find the history date minimizing abs(date - candidate)
            # Break ties by earlier date
            distances = (df["date"] - candidate).abs()
            min_dist = distances.min()
            candidates = df[distances == min_dist]
            # Break ties by earlier date (sort and take first)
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
