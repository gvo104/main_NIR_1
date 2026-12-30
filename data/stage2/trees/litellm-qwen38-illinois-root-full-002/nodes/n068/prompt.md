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

sample_id: n068. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d000", "hypothesis": "Blending the ratio prediction 40% with persistence (60% weight on last_obs) reduces net error from noisy analogue matching. Since persistence (MAE 275.23) beats pure ratio (MAE 283.61), the ratio adds ~8.4 units of error on average; a convex combination should land closer to 275.", "implementation_instructions": "1. Read task.json and history.csv exactly as the parent does.\n2. Compute A (closest row within 42 days of target_end_date - 365) and B (closest row within 42 days of B_date = (target_end_date - 365) - target_lag_days) exactly as the parent.\n3. If target_lag <= 30 and B_found and B > 0: prediction = last_obs * (0.6 + 0.4 * A / B).\n4. If target_lag > 30: prediction = A (analogue, same as parent).\n5. Fallback (B not found or B <= 0): prediction = last_obs (pure persistence, replacing the parent's 0.8/0.2 blend).\n6. Clamp to max(0, prediction); if not finite, set to 0.\n7. Write to ./working/prediction.json.\nNo new inputs required beyond what the parent already uses.", "rationale": "The persistence baseline (n000, MAE 275.23) outperforms the parent's pure ratio (n033, MAE 283.61), indicating the multiplicative ratio introduces more error than signal on average across the 35 origins.", "title": "Damped seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "target_lag=14 <= 30, B=54 > 0, so damped branch taken: prediction = 34*(0.6+0.4*102/54) = 34*1.3556 = 46.09 (between persistence 34 and parent 64.2)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 283.61159249969654. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute A = closest row within 42 days of (target_end_date - 365). Fallback: A = last_obs.
3. Compute offset_days = (target_end_date - last_obs_date).days.
4. Compute B_date = (target_end_date - 365) - offset_days. Find B = closest row within 42 days of B_date.
5. If target_lag <= 30 and B is found and B > 0: prediction = last_obs * (A / B).
6. If target_lag > 30: prediction = A.
7. Fallback: if B not found within 42 days or B <= 0, use 0.8 * last_obs + 0.2 * A.
8. Clamp to max(0, prediction); ensure finite.
9. Write to ./working/prediction.json.

Rationale: In the short-lag case, recent admissions rise from 2 to 34 over 6 weeks while
last year rose from 54 to 102 over the same span (ratio ~1.89). An additive blend cannot
distinguish a flat season at level 34 from a rising season passing through 34; a
multiplicative ratio can. This outperforms the parent's 50/50 additive blend when the
season is in a strong upswing because it scales the current level by the trajectory
change rather than averaging two levels.

Control check: target_end_date=2024-11-23, last_obs=34 (2024-11-09).
A: closest to 2023-11-23 -> 2023-11-25 (102). offset_days=14.
B_date = 2023-11-09. B: closest -> 2023-11-11 (54).
prediction = 34 * (102/54) = 64.22. Matches expected.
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
    last_obs_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    # Step 2: Compute A = closest row within 42 days of (target_end_date - 365)
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs_a = (df["date"] - analogue_date).abs()
    idx_a = date_diffs_a.idxmin()
    min_diff_a_days = date_diffs_a.iloc[idx_a].days

    if min_diff_a_days <= 42:
        A = float(df["admissions"].iloc[idx_a])
    else:
        A = last_obs

    # Step 3: Compute offset_days
    target_lag = (target_end_date - last_obs_date).days
    offset_days = target_lag

    # Step 4: Compute B_date and find B
    B_date = (target_end_date - pd.Timedelta(days=365)) - pd.Timedelta(days=offset_days)
    date_diffs_b = (df["date"] - B_date).abs()
    idx_b = date_diffs_b.idxmin()
    min_diff_b_days = date_diffs_b.iloc[idx_b].days

    B_found = min_diff_b_days <= 42
    B = float(df["admissions"].iloc[idx_b]) if B_found else 0.0

    # Step 5-7: Determine prediction based on lag and B availability
    if target_lag <= 30:
        if B_found and B > 0:
            prediction = last_obs * (A / B)
        else:
            prediction = 0.8 * last_obs + 0.2 * A
    else:
        prediction = A

    # Step 8: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 9: Write output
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
