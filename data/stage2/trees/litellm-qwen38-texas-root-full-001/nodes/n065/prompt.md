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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "When the last released observation is more than 21 days before target_end_date, the current observation is from a different seasonal phase, so the direct 52-week analogue should be used instead of multiplying it by a long seasonal ratio. This should reduce over-extrapolation on the 161-203 day validation origins while leaving the 14-day origins on the parent ratio.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Filter rows to date <= issue_date and sort. If empty, write 0. recent = last admission; last_obs_date = last date; lag_days = (target_end_date - last_obs_date).days. If lag_days <= 21, preserve the parent mechanism: A = target_end_date - 364 days; analogue = value at A ±14; aligned_ref = value at last_obs_date - 364 ±14; if analogue and aligned_ref > 0, prediction = recent*analogue/aligned_ref; else if pre_ref = value at target_end_date - 378 ±14 and pre_ref > 0 and analogue exists, use recent*analogue/pre_ref; else if analogue exists use analogue; else mean last 3. If lag_days > 21, use A = target_end_date - 364 days; if analogue exists prediction = analogue; else prediction = mean of last 3. Clamp to finite nonnegative. No future rows are used.", "rationale": "The fixed long_lag case has target_lag_days=203, last observation 2024-04-27=150, 52-week analogue 2023-11-18=373, and aligned denominator 2023-04-29=110. The parent's ratio would output 508.64, but the same-target-season anchor is 373. The validation lag distribution has only 14-day and 161-203-day origins, so a 21-day calendar-lag guard cleanly separates them.", "title": "Long-lag direct analogue guard", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Lag 203 > 21 triggers direct analogue; prediction = 373 from 2023-11-18, not 150*373/110=508.64 using 2023-04-29."}}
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
Aligned Seasonal Ratio for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute d0 = target_end_date - 364 days. Find analogue = value at d0 (±14 days).
3. Compute last_obs_date = date of the last row in history.
4. Compute aligned_ref_date = last_obs_date - 364 days.
5. Find aligned_ref = value at aligned_ref_date (±14 days) from history.
6. Get recent = last observation value.
7. If aligned_ref is not None and aligned_ref > 0 and analogue is not None:
   prediction = recent * (analogue / aligned_ref).
8. Fallback if aligned_ref is missing or zero:
   a. Use pre_analogue (target_end_date - 378 days, ±14 days) as denominator.
   b. If that is also missing or zero: use analogue directly.
   c. If analogue is also missing: mean of last 3 observations.
9. Clamp to nonnegative finite.

Applicability: Unlike the parent which gates on circular day-of-year distance
and falls back to the direct analogue for cross-season origins, this approach
always uses ratio scaling but aligns the denominator to the last observation's
calendar position. For long-lag origins where the last observation is 4-6 months
before the target, the aligned denominator captures the true seasonal trajectory
between the current position and the target, rather than an irrelevant mid-season
week-over-week change. For same-season origins where the last observation is close
to the target, the aligned_ref naturally approaches the analogue value, yielding
a ratio near 1 and a prediction close to the recent observation.

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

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
        # Step 2: Compute d0 = target_end_date - 364 days (52-week analogue)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        analogue = find_value_at_date(df, d0, max_diff_days=14)

        # Step 3: Get last observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Step 4: Compute aligned_ref_date = last_obs_date - 364 days
        aligned_ref_date = pd.Timestamp(last_obs_date - timedelta(days=364))
        aligned_ref = find_value_at_date(df, aligned_ref_date, max_diff_days=14)

        # Step 7: Main mechanism - aligned seasonal ratio
        if aligned_ref is not None and aligned_ref > 0 and analogue is not None:
            prediction = recent * (analogue / aligned_ref)
        else:
            # Step 8a: Fallback - use pre_analogue (target_end_date - 378 days)
            d1 = pd.Timestamp(target_end_date - timedelta(days=378))
            pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

            if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
                prediction = recent * (analogue / pre_analogue)
            elif analogue is not None:
                # Step 8b: Use analogue directly
                prediction = analogue
            else:
                # Step 8c: Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Step 9: Clamp to nonnegative finite
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
