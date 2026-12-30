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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "On long-lag origins (target_lag_days > 14), the last observation is 5–6 months old and from a different flu season. A very light seasonal reference (weight 0.08) provides a small correction toward the seasonal norm without the large bias seen in heavier blends. Expected effect: marginal improvement on the 7 long-lag origins with no change on the 28 short-lag origins.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. 2. Read ./input/history.csv, parse dates, sort ascending. 3. Compute target_lag_days = (target_end_date - last_obs_date).days. 4. If target_lag_days <= 14: prediction = last_observation (pure persistence). 5. If target_lag_days > 14: compute analogue_date = target_end_date - 364 days. Find the row in history whose date is closest to analogue_date (minimum absolute date difference). If found and n_rows >= 53: prediction = 0.92 * last_obs + 0.08 * analogue_value. If not found or n_rows < 53: prediction = last_obs (fallback to persistence). 6. Ensure prediction is finite and nonnegative; if not, use the median of all admissions. 7. Write {\"prediction\": <value>} to ./working/prediction.json.", "rationale": "n004 (full annual analogue on long-lag) increased MAE from 407.74 to 416.54, implying the analogue carries some signal but is too strong at weight 1.0. The parent's 0.4 weight was still too heavy (MAE 512.27). A weight of 0.08 reduces the analogue's influence by 5× relative to the parent, keeping the prediction close to persistence while allowing a small seasonal adjustment.", "title": "Persistence with minimal seasonal nudge (long-lag only)", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-20", "2024-04-27"], "expected": "Prediction = 0.92*266 + 0.08*652 = 296.88, where 266 is the last observation (2024-04-27) and 652 is the value on 2023-11-18 (closest to target_end_date - 364d = 2023-11-17)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
