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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "Averaging the ratio over the last 4 observations (rather than a single point) reduces noise in the year-to-year severity estimate, and capping the damped multiplier to [0.7, 1.4] prevents extreme extrapolation. This preserves the ratio's directional signal (current season stronger/weaker than last year) while bounding the maximum per-origin error.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, parse dates, sort by date. 2. If history empty, write 0.0. 3. Compute gap = (target_end_date - last_obs_date).days. 4. If gap <= 28: prediction = last_obs_value. 5. If gap > 28: find A = value closest to (target_end_date - 364 days) within ±7 days. If A not found: prediction = last_obs_value. 6. Otherwise: take the last min(4, len(df)) observations. For each observation obs_i at date d_i, find B_i = value closest to (d_i - 364 days) within ±7 days. Collect ratios r_i = obs_i / B_i for all valid pairs where B_i > 0. 7. If at least 2 valid ratios: mean_ratio = mean(r_i); damped = clip(1 + 0.3*(mean_ratio - 1), 0.7, 1.4); prediction = A * damped. 8. If exactly 1 valid ratio: use single-point ratio with same cap. 9. If 0 valid ratios (all B_i missing or zero): prediction = 0.5*A + 0.5*last_obs_value. 10. Clamp to [0, inf], ensure finite. Write to ./working/prediction.json.", "rationale": "On the long_lag case, the parent's single-point ratio is 266/137=1.94, giving a damped factor of 1.28 and prediction of 836. If the last observation is an outlier (e.g., a spike week), the ratio is misleading. Using the mean of 4 ratios and capping at 1.4 limits the prediction to at most 1.4*652=913, and the multi-point average is less sensitive to any single anomalous week.", "title": "Capped multi-point seasonal ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-20", "2024-04-27", "2023-11-18"], "expected": "prediction is in the range [456, 913] (i.e., between 0.7*A and 1.4*A where A=652 from 2023-11-18) and strictly greater than 652, since the 2024 spring observations (243, 266) substantially exceed the 2023 spring analogue (137 at 2023-04-29), ensuring mean_ratio > 1 and damped > 1"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 437.59178310740356. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal ratio for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap > 28 (long-gap branch):
   a) Find the history row closest to (target_end_date - 364 days) within ±7 days; call its value A.
   b) Find the history row closest to (last_obs_date - 364 days) within ±7 days; call its value B.
   c) If both A and B found and B > 0:
      ratio = last_obs / B
      damped = 1 + 0.3 * (ratio - 1)
      prediction = A * damped
   d) If B not found or B == 0: fallback to parent blend (0.5*A + 0.5*last_obs).
   e) If A not found: persistence (last_obs).
4. If gap <= 28 (short-gap branch): persistence (last observation value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: 0.0.

The key insight over the parent (which used a fixed 50/50 additive blend) is that
the multiplicative ratio of current-season level to last-year level at the last
observation point captures year-to-year severity differences more accurately.
When the current season is much stronger (e.g., ratio ~1.94), the damped ratio
scales the target's analogue proportionally rather than averaging additively.
"""

import json
import math
import os
import pandas as pd


def find_analogue(df, target_date, tol_days=7):
    """Find the value in df closest to target_date within tol_days. Returns (value, found)."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return float(df["admissions"].loc[min_diff_idx]), True
    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-gap branch: persistence
        prediction = last_obs_value
    else:
        # Long-gap branch: damped seasonal ratio
        # Find target's 364-day analogue (A)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, A_found = find_analogue(df, target_analogue_date, tol_days=7)

        if not A_found:
            # A not found: persistence
            prediction = last_obs_value
        else:
            # Find last_obs's 364-day analogue (B)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)
            B, B_found = find_analogue(df, last_obs_analogue_date, tol_days=7)

            if B_found and B > 0:
                # Compute damped seasonal ratio
                ratio = last_obs_value / B
                damped = 1.0 + 0.3 * (ratio - 1.0)
                prediction = A * damped
            else:
                # B not found or B == 0: fallback to parent blend
                prediction = 0.5 * A + 0.5 * last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = last_obs_value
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
