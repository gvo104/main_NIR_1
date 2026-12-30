# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "When the latest released observation is far from target, an out-of-season spring ratio is a weak predictor of next winter; using only the 52-week seasonal anchor for gap >112 days leaves 14-day origins unchanged and should reduce long-lag MAE.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort ascending, keep dates <= issue_date. If history is empty, write prediction 0 and stop. Let latest_date=max(date) and gap=(target_end_date-latest_date).days. Compute A at target_end_date-364 by exact match then nearest within 7 days; if none, A=mean of last min(4,len) admissions. If gap >112, set prediction=A and do not compute a current-season ratio. If gap <=112, use the parent ratio rule: scan rows from latest to oldest, find the first row whose prior value at date-364 (exact or within 7 days) is positive, set ratio=current/prior, and prediction=ratio*A; if no valid ratio, prediction=A. Ignore zero or missing prior denominators. Clamp nonfinite or negative prediction to 0. Write the JSON object with key prediction to ./working/prediction.json.", "rationale": "Parent's 361.9 MAE includes seven long-gap origins; long_lag has target_lag_days 203, latest row 2024-04-27=150, target anchor 2023-11-18=373, and the parent's first valid ratio would use the distant spring pair 2024-04-27/2023-04-29=150/110.", "title": "Long-gap seasonal anchor guard", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "gap=203 days triggers the long-gap branch; forecast uses 2023-11-18=373 as the seasonal anchor and does not multiply by 2024-04-27/2023-04-29, so prediction is 373.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 361.9120130747028. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Ratio-Scaled 52-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is the 52-week seasonal analogue (last year's value
at the same point in the season). To account for year-to-year intensity changes,
we scale the analogue by the ratio of the most recent observation to its own
52-week analogue. When the current season is running stronger (or weaker) than
last year at a comparable point, the forecast is adjusted proportionally.

Steps:
1. Read task.json and history.csv; filter to dates <= issue_date.
2. Compute d0 = target_end_date - 364 days. Find A: the admissions value at d0
   (exact match), or nearest within ±7 days. If neither found, fall back to mean
   of last min(4, len(df)) values.
3. Iterate observations from most recent to oldest. For each observation (date r,
   value R): compute r_analogue = r - 364 days. If a row exists at r_analogue
   (exact or within ±7 days) with value R_a > 0, set ratio = R / R_a and break.
4. If a valid ratio is found, prediction = ratio * A.
5. If no valid ratio found, prediction = A.
6. If df is empty, prediction = 0.
7. Clamp: if not finite or negative, set to 0.
8. Write to ./working/prediction.json.

Applicability: Best when the history contains observations from both the current
season and the prior season at comparable points. The ratio captures the relative
intensity of the current season versus last year, providing a data-driven scaling
factor that adapts to year-to-year flu season variation.

Material deviation: For the analogue lookup in step 3, a ±7-day tolerance is used
(in addition to exact match) to handle potential gaps in the data, consistent with
the tolerance used in step 2 for finding A.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, tol_days=7):
    """Find the admissions value at target_date (exact or within tol_days)."""
    # Try exact match first
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Try within tolerance
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask_tol = date_diff <= tol_days
    if mask_tol.any():
        # Find the closest one
        closest_idx = date_diff[mask_tol].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Step 2: Compute d0 and find A (the 52-week analogue value)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        A = find_value_at_date(df, d0, tol_days=7)

        if A is None:
            # Fallback: mean of last min(4, len(df)) values
            last_n = min(4, len(df))
            A = float(df["admissions"].tail(last_n).mean())

        # Steps 3-5: Find ratio from most recent observation with valid analogue
        ratio = None
        # Iterate from most recent to oldest
        for i in range(len(df) - 1, -1, -1):
            r_date = df.loc[i, "date"]
            R = float(df.loc[i, "admissions"])
            r_analogue = r_date - pd.Timedelta(days=364)
            R_a = find_value_at_date(df, r_analogue, tol_days=7)
            if R_a is not None and R_a > 0:
                ratio = R / R_a
                break

        if ratio is not None:
            prediction = ratio * A
        else:
            prediction = A

    # Step 7: Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
