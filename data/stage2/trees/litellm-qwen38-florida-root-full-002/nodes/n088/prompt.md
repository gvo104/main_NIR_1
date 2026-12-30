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

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "The last single observation can be a noisy spike (e.g., 347 following 101 in the short_lag case). Replacing it with a 2-week mean reduces variance in the ratio multiplier, yielding a more stable prediction when the most recent week is an outlier relative to the preceding week.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. In the short-gap branch (gap<=28), compute smoothed_level = mean of the last min(2, len(df)) admissions values instead of last_obs_value. 3. Compute A and B as before (target_analogue_date and lastobs_analogue_date, ±7 days). 4. If A and B found and B>0: ratio_pred = smoothed_level * (A/B); prediction = 0.7*ratio_pred + 0.3*A. 5. Fallbacks unchanged from parent (if B missing/zero: 0.5*A+0.5*smoothed_level; if A missing: smoothed_level). 6. Long-gap branch unchanged. 7. Clamp nonnegative, write prediction.json.", "rationale": "In the short_lag fixed input, the last two observations are 101 (2024-11-02) and 347 (2024-11-09), a 3.4x jump. The parent uses only 347 as the current level, amplifying this spike through the ratio 347*(701/462)≈527. A 2-week mean of 224 gives ratio 224*(701/462)≈340, a more moderate estimate.", "title": "2-week smoothed current level for short-gap ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "smoothed_level=(101+347)/2=224; ratio_pred=224*(701/462)≈340.3; prediction=0.7*340.3+0.3*701≈448.5, which is lower than the parent's ≈579."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 357.914629701675. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Blend seasonal ratio with raw annual analogue for short-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) target_analogue_date = target_end_date - 364 days; find A (±7 days).
   b) lastobs_analogue_date = last_obs_date - 364 days; find B (±7 days).
   c) If A and B found and B > 0: ratio_pred = last_obs_value * (A / B);
      prediction = 0.7 * ratio_pred + 0.3 * A.
   d) Fallback if B not found or B == 0: prediction = 0.5 * A + 0.5 * last_obs_value
      (if A found), else persistence.
   e) Fallback if A not found: prediction = last_obs_value.
4. If gap > 28 (long-gap branch):
   a) analogue_date = target_end_date - 364 days; find A (±7 days).
   b) If A found: prediction = 0.5 * A + 0.5 * last_obs_value.
   c) Fallback if A not found: use persistence.
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

The 70/30 blend caps the effective ratio multiplier, preventing extreme
amplification when B is small relative to A, while retaining the seasonal
progression signal from the ratio component.
"""

import json
import math
import os
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].loc[min_diff_idx])
    return None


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
        # Short-gap branch: blended seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            ratio_pred = last_obs_value * (A / B)
            prediction = 0.7 * ratio_pred + 0.3 * A
        elif A is not None:
            # B not found or B == 0: blend analogue with persistence
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # A not found: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: damped analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_closest_value(df, analogue_date)

        if A is not None:
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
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
