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

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "The prior-year ratio between the target week and the current week captures seasonal acceleration/deceleration better than a local linear trend. When admissions are in a rising seasonal phase, the ratio > 1 amplifies the current level; in a falling phase, ratio < 1 dampens it. Expected to reduce MAE on the 28 short-lag origins where the seasonal shape is non-linear.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. For short lag (target_lag_days <= 28): a) Compute seasonal_target_date = target_end_date - 365 days. Find the row in df closest to this date within 14 days (tie-break: earlier date). Call its admissions 'st_adm'. b) Compute seasonal_current_date = last_date - 365 days. Find the row in df closest to this date within 14 days (tie-break: earlier date). Call its admissions 'sc_adm'. c) If both found and sc_adm > 0: ratio = st_adm / sc_adm; prediction = last_admissions * ratio. d) Fallback (either not found or sc_adm == 0): use parent's damped 4-week trend (find row near last_date - 28 days within 14 days, compute slope, prediction = last_admissions + 0.5*slope; if no suitable row, prediction = last_admissions). 3. For long lag: keep parent's seasonal anchor unchanged. 4. Clip to nonnegative, write output.", "rationale": "The parent's damped 4-week slope is a local linear approximation that ignores the broader seasonal context. The calendar_rows for short_lag show 2023-11-11=427 and 2023-11-25=534, a ratio of ~1.25, indicating last year was accelerating at this point. The current level (182 on 2024-11-09) is well below last year's absolute level, but the ratio encodes the expected directional change over the next 2 weeks.", "title": "Seasonal ratio scaling for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "prediction > 200 (182 * 534/427 ≈ 227.5), because the prior-year ratio exceeds 1.2 indicating seasonal acceleration"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 486.0857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped 4-week trend for short lag with seasonal anchor for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Find the row closest to (last.date - 28 days), accepting only if within 14 days.
  2. If found, compute slope = (last.admissions - old.admissions) / ((last.date - old.date).days / 7).
     If the denominator is zero (same date), set slope = 0.
  3. prediction = last.admissions + 0.5 * slope (damped trend).
  4. If no suitable old row exists, fall back to persistence (last.admissions).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row within 14 days of anchor (tie-break: earlier date).
  3. If found, prediction = that row's admissions.
  4. Fallback: persistence (last.admissions).
- Output is clipped to nonnegative.

Deviation from parent:
- The short-lag branch now adds a damped 4-week slope instead of pure persistence.
  This captures recent momentum when admissions are clearly rising or falling,
  while producing nearly the same forecast when the trend is flat.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: damped 4-week trend
            target_old_date = last_date - timedelta(days=28)
            distances = (df["date"] - target_old_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                old_row = candidates.sort_values("date").iloc[0]
                old_date = old_row["date"]
                old_admissions = old_row["admissions"]

                delta_days = (last_date - old_date).days
                if delta_days == 0:
                    slope = 0.0
                else:
                    slope = (last_admissions - old_admissions) / (delta_days / 7.0)

                prediction = last_admissions + 0.5 * slope
            else:
                # No suitable old row, fall back to persistence
                prediction = last_admissions
        else:
            # Long lag: seasonal anchor
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                prediction = last_admissions

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
