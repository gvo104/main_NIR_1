# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n038. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d000", "hypothesis": "Averaging the last 4 weeks reduces single-week noise in the persistence forecast. Expected to help when the latest week is a spike or dip relative to the recent level, which is common during low-activity periods (values near 0-15) and early season transitions where individual weeks fluctuate widely.", "implementation_instructions": "1. Read task.json for target_end_date and history.csv as in the parent. 2. Sort by date, filter nonfinite admissions. 3. If n==0, prediction=0. 4. Compute lag_days = (target_end_date - latest_date).days, clamped to >=0. 5. If lag_days <= 28: prediction = mean of the last min(4, n) observations. 6. If lag_days > 28: compute anchor_date = target_end_date - 364 days; find closest row within 28 days; if found use its value, else use latest value. 7. Clamp to finite nonnegative. Fallback: if n < 4, use mean of all n observations.", "rationale": "In the short_lag case, the last 6 weeks are [7, 0, 5, 7, 15, 55]. The latest value (55) is a sharp spike from the prior week (15). The 4-week mean (20.5) is more representative of the recent level and less sensitive to a single anomalous week. Across the 28 fresh origins, this smoothing should reduce MAE when individual weeks are noisy.", "title": "4-week trailing mean for fresh origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals mean of last 4 weeks = (55+15+7+5)/4 = 20.5, not the latest value 55"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-gated persistence-seasonal forecast.

Mechanism: Input availability creates two regimes. When the latest observation
is within 28 days of target_end_date (fresh data), the current weekly level is
more predictive than a prior-year lookup. When the latest observation is far
older (stale data), the same-week-last-year anchor is less stale than the
latest observation.

Steps:
1. Read task.json for target_end_date and history.csv.
2. Sort by date, filter out nonfinite admissions.
3. If history is empty, prediction = 0.
4. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
5. Compute anchor_date = target_end_date - 364 days.
6. Find the closest history row to anchor_date; if within 28 days, use its
   admissions as anchor_val; otherwise anchor_val = None.
7. If lag_days <= 28: prediction = latest_val (persistence).
   If lag_days > 28: prediction = anchor_val if available, else latest_val.
8. Clamp to finite nonnegative number.

Rationale: The persistence ancestor had MAE 370.457, lower than the parent's
532.714 (seasonal naive). Gating on the computed lag should reduce fresh-origin
errors while retaining seasonal behavior for stale origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter out nonfinite admissions
        df = df[df["admissions"].apply(lambda x: np.isfinite(x))].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            # Latest observation
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            # Compute anchor date (same week last year: 52 weeks = 364 days)
            anchor_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to anchor_date
            diffs = (df["date"] - anchor_date).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=28):
                anchor_val = float(df["admissions"].iloc[idx])
            else:
                anchor_val = None

            # Gate on lag
            if lag_days <= 28:
                prediction = latest_val
            else:
                if anchor_val is not None:
                    prediction = anchor_val
                else:
                    prediction = latest_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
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
