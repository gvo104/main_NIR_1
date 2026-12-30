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

sample_id: n090. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d000", "hypothesis": "The last_obs in long-gap origins (161-203 days before target) is from a different influenza season (spring vs. fall/winter peak). Blending it at 0.5 weight introduces systematic downward bias. Using the 364-day analogue alone (or a ±1 week average around it) should reduce MAE on the 7 long-gap origins by removing cross-season contamination.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date. 2. Compute gap = (target_end_date - last_obs_date).days. 3. If gap <= 28: keep the parent's damped trend logic unchanged (last 4 obs, OLS slope, 0.5 damping). 4. If gap > 28: compute analogue_date = target_end_date - 364 days. Find all history rows within ±14 days of analogue_date. If one or more found: prediction = mean of their admissions values. If none found within ±14 days: widen to ±21 days. If still none: fallback to last_obs_value (persistence). 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback for empty history: output 0.0.", "rationale": "In the long_lag case, last_obs is 2024-04-27 (value 266, spring) while the target 2024-11-16 is in peak flu season. The 364-day analogue 2023-11-18 has value 652. The current blend gives 0.5*652+0.5*266=459, which is 193 below the analogue. Given the 2023 seasonal trajectory (462 on 11-11, 652 on 11-18, 701 on 11-25), the true 2024-11-16 value is likely near 600-700, making the current blend significantly too low.", "title": "Pure 364-day analogue for long-gap origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Long-gap branch taken (gap=203>28). The 364-day analogue for 2024-11-16 is 2023-11-18 (value 652). Prediction should equal 652 (or the mean of rows within ±14 days of 2023-11-18), not the parent's 459."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 342.45285714285717. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped trend extrapolation for short-gap origins with damped 364-day analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) Take the last min(4, len(df)) observations.
   b) If count >= 3: fit OLS slope (x=0..n-1, y=values). prediction = last_obs + 0.5 * slope.
   c) If count < 3: prediction = last_obs (persistence fallback).
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days.
   b) Find the history row closest to analogue_date within ±7 days; call its value A.
   c) If found: prediction = 0.5 * A + 0.5 * last_obs_value.
   d) Fallback if no row within ±7 days: use persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

This extends the parent's persistence-based short-gap branch with a damped linear trend
that captures short-term momentum (seasonal ramp-up or decline) while remaining conservative
via the 0.5 damping factor on the slope. The long-gap branch retains the parent's damped
364-day analogue logic.
"""

import json
import math
import os
import numpy as np
import pandas as pd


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
        # Short-gap branch: damped linear trend
        n = min(4, len(df))
        recent = df["admissions"].iloc[-n:].values.astype(float)

        if n >= 3:
            x = np.arange(n, dtype=float)
            y = recent
            # OLS slope: slope = cov(x,y) / var(x)
            slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum(
                (x - x.mean()) ** 2
            )
            prediction = last_obs_value + 0.5 * slope
        else:
            # Persistence fallback for very short history
            prediction = last_obs_value
    else:
        # Long-gap branch: damped 364-day analogue (parent logic)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to analogue_date within ±7 days
        date_diff = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diff.idxmin()
        min_diff = date_diff.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=7):
            A = float(df["admissions"].loc[min_diff_idx])
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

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
