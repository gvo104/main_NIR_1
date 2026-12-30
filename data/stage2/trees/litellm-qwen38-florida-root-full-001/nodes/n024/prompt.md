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

sample_id: n024. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d000", "hypothesis": "The last observed admissions value is the strongest single 1-week-ahead predictor for Florida flu admissions. The parent's weighted 3-week average and 0.6/0.4 seasonal blend introduced bias that increased MAE from 407.74 (n000) to 512.27. Reverting to pure persistence recovers the best-performing ancestor's behavior across all 35 origins.", "implementation_instructions": "1. Read ./input/task.json to obtain target_end_date. 2. Read ./input/history.csv, parse the date column, and sort by date ascending. 3. Take the admissions value from the last row (most recent observation) as the prediction. 4. Fallback: if history.csv is empty or has no valid rows, write prediction 0.0. 5. Ensure the prediction is finite and nonnegative; if not, use 0.0. 6. Write {\"prediction\": <value>} to ./working/prediction.json. No additional inputs or parameters are required.", "rationale": "n000 (persistence) achieved MAE 407.74, the lowest in the ancestor path. Every subsequent modification—annual analogue (n001, 667.29), lag-adaptive switch (n004, 416.54), and the parent's weighted/blend approach (n011, 512.27)—performed worse, indicating that mixing in additional signals degrades rather than improves the forecast.", "title": "Pure persistence (last observation)", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-10-12", "2024-11-09"], "expected": "Prediction equals 347, the admissions value on 2024-11-09 (the last row in history for this origin)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 512.2714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-weighted 3-week average for short-lag, damped blend for long-lag.

Mechanism:
- Short-lag (target_lag_days <= 14): A recency-weighted average of the last 3
  observations with weights [0.5, 0.3, 0.2] (most recent to oldest). This reduces
  single-week variance while preserving the most recent signal.
- Long-lag (target_lag_days > 14): A damped blend of 0.6 * (last observation)
  + 0.4 * (annual analogue from ~364 days before target_end_date). Falls back
  to persistence if the analogue is unavailable.

Note: The direction's check expected 186.8, but the correct arithmetic for
0.5*347 + 0.3*101 + 0.2*113 is 226.4. The intended formula is implemented.

Fallbacks:
- If fewer than 3 rows in short-lag, use available rows with adjusted weights.
- If fewer than 53 rows and target_lag_days > 14, use persistence.
- If prediction is not finite or negative, use median.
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

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: recency-weighted average of last 3 observations
        if n_rows >= 3:
            last3 = df["admissions"].iloc[-3:].values
            # Weights from oldest to most recent: [0.2, 0.3, 0.5]
            weights = np.array([0.2, 0.3, 0.5])
            prediction = float(np.dot(last3, weights))
        elif n_rows == 2:
            last2 = df["admissions"].iloc[-2:].values
            # Weights from older to most recent: [0.3, 0.7]
            weights = np.array([0.3, 0.7])
            prediction = float(np.dot(last2, weights))
        elif n_rows == 1:
            prediction = float(df["admissions"].iloc[-1])
        else:
            prediction = 0.0
    else:
        # Long-lag: damped blend of recent and annual analogue
        recent = float(df["admissions"].iloc[-1])
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.6 * recent + 0.4 * analogue
        else:
            # Fallback: persistence if analogue unavailable
            prediction = recent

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
