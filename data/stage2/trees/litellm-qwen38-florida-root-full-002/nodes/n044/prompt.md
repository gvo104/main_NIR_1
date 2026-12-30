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

sample_id: n044. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d000", "hypothesis": "The trajectory of recent admissions (seasonal ramp-up or decline) contains predictive signal that pure persistence discards. A damped linear trend captures short-term momentum while remaining conservative, expected to reduce MAE on the 28 short-gap origins where the parent uses only the last value.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv sorted by date. 2. Compute gap = (target_end_date - last_obs_date).days. 3. If gap <= 28 (short-gap branch): take the last min(4, len(df)) observations. If count >= 3: fit OLS slope (x=0..n-1, y=values). prediction = last_obs + 0.5 * slope. If count < 3: prediction = last_obs (persistence fallback). 4. If gap > 28 (long-gap branch): retain parent logic (0.5*analogue + 0.5*last_obs, with persistence fallback if no analogue within 7 days). 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback for empty history: 0.0.", "rationale": "In the short_lag case, recent values show a sharp rise (101 on 2024-11-02 to 347 on 2024-11-09), indicating seasonal acceleration that persistence (prediction=347) underestimates for the target week 2024-11-23.", "title": "Damped trend extrapolation for short-gap origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Last 4 values [135,113,101,347] give OLS slope 62.4; prediction = 347 + 0.5*62.4 = 378.2 (vs parent 347)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 405.9428571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped 364-day analogue for long-gap origins, with persistence for short-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days.
   b) Find the history row closest to analogue_date within ±7 days; call its value A.
   c) If found: prediction = 0.5 * A + 0.5 * last_obs_value.
   d) Fallback if no row within ±7 days: use persistence (last_obs_value).
4. If gap <= 28 (short-gap branch): use persistence (last observation value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

This damps the raw 364-day analogue by blending it equally with the last observed
value, which should be more robust to year-to-year severity differences while
still capturing some seasonal signal. The parent used the raw analogue (no damping),
which performed worse than pure persistence on the long-gap origins; this 50/50
blend sits between the two extremes.
"""

import json
import math
import os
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
        # Short-gap branch: persistence
        prediction = last_obs_value
    else:
        # Long-gap branch: damped 364-day analogue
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
