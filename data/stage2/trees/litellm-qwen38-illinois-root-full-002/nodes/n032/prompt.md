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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "The persistence baseline (MAE 275.23) outperforms the parent's 50/50 blend (MAE 342.96), indicating the analogue receives too much weight at 14-day horizons. Shifting to 80% last-observation + 20% analogue should reduce MAE on the 28 short-lag origins while preserving long-lag behavior.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute analogue_date = target_end_date - 365 days. Find closest row within 42 days; call its value A. Fallback: A = last_obs if no row within 42 days. 3. Compute target_lag = (target_end_date - last_obs_date).days. 4. If target_lag <= 30: prediction = 0.8 * last_obs + 0.2 * A. 5. If target_lag > 30: prediction = A. 6. Clamp to max(0, prediction); ensure finite. 7. Write to ./working/prediction.json. Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback for missing analogue: A = last_obs makes prediction = last_obs regardless of branch.", "rationale": "Ancestor n000 (persistence, MAE 275.23) beats parent n015 (50/50 blend, MAE 342.96) by 67.7 MAE points, showing the last observation is a stronger predictor than the equal-weight blend for short-lag origins.", "title": "Recency-anchored blend (80/20)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "prediction = 0.8*34 + 0.2*102 = 47.6, which is below the parent's 60.25 and above the persistence value of 34"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 342.95714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Analogue blended with recent seasonal level for weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute analogue_date = target_end_date - 365 days.
2. Find the closest row within 42 days of analogue_date; call its value A.
   Fallback if no row within 42 days: A = last observation value.
3. Compute recent_level = mean of the last min(4, n) admissions values.
4. Compute target_lag = (target_end_date - last_obs_date).days.
5. If target_lag <= 30: prediction = 0.5 * A + 0.5 * recent_level.
6. If target_lag > 30: prediction = A (pure seasonal naive).
7. Clamp to max(0, prediction); ensure finite.
8. Write to ./working/prediction.json.

Rationale: For short-lag origins, recent observations carry information about the
current season's trajectory that the raw analogue discards. Blending the analogue
with the mean of the last 4 observations at 50/50 weight reduces prediction variance
by anchoring to both the seasonal position and the current level. For long-lag origins,
the raw analogue is retained since no recent same-season data exists.

Deviations from parent: The parent used pure seasonal naive (analogue only). This
implementation adds a 50/50 blend with the recent 4-week mean when the target is
within 30 days of the last observation, capturing the current season's level.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Step 1-2: Compute analogue
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        A = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        A = float(df["admissions"].iloc[-1])

    # Step 3: Compute recent level (mean of last min(4, n) observations)
    k = min(4, n)
    recent_level = float(df["admissions"].iloc[-k:].mean())

    # Step 4: Compute target lag in days
    last_obs_date = df["date"].iloc[-1]
    target_lag = (target_end_date - last_obs_date).days

    # Step 5-6: Blend or use pure analogue based on lag
    if target_lag <= 30:
        prediction = 0.5 * A + 0.5 * recent_level
    else:
        prediction = A

    # Step 7: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 8: Write output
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
