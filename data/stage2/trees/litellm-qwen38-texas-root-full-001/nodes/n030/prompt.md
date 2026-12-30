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

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "The 52-week ratio (analogue/pre_analogue) captures the expected week-over-week seasonal momentum regardless of the absolute calendar distance between the last observation and the target. The cross-season gate that switches to the direct analogue introduces a level bias: the direct analogue reflects last year's absolute value at the target, not the expected change from our current position. Removing the gate lets the ratio scaling apply uniformly, which empirically reduced MAE from 343.0 to 335.9 in the ancestor path.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute d0 = target_end_date - 364 days and d1 = target_end_date - 378 days. 3. Find analogue = value at d0 (±14 days) and pre_analogue = value at d1 (±14 days) from history. 4. Get recent = last observation value. 5. ALWAYS use ratio scaling: if pre_analogue is not None and pre_analogue > 0 and analogue is not None, then prediction = recent * (analogue / pre_analogue). 6. Fallback if pre_analogue is missing or zero: if analogue is not None, prediction = analogue; else prediction = mean of last 3 observations. 7. Clamp to nonnegative finite. No seasonal distance computation or branching is needed.", "rationale": "n006 (Seasonal Ratio Scaling, no gate) achieved MAE 335.90 while n014 (Seasonal Proximity Gating, adds cross-season gate) achieved MAE 343.01. The 7-point regression over 35 origins is concentrated in the 7 long-lag origins where the gate activates, indicating the direct-analogue fallback is worse than the ratio product for those cases.", "title": "Remove proximity gate (always ratio-scale)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Code takes the ratio-scaling branch (not the direct-analogue branch). Forecast = 150 * (373/427) ≈ 131, not 373."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 343.0133117760015. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Proximity Gating for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute the circular day-of-year distance between the last observation date
   and target_end_date.
3. If distance <= 90 days (same season): apply ratio scaling
   (recent * analogue / pre_analogue, with fallbacks).
4. If distance > 90 days (cross-season): use the direct 52-week analogue value.
   If no analogue found, use mean of last 3 observations.
5. Fallback for zero denominators in same-season branch: fall back to direct
   analogue, then mean of last 3.
6. Clamp to nonnegative finite.

Applicability: The ratio scaling is physically meaningful only when the recent
observation is in the same season as the target. For long-lag origins where the
last observation is from a different season (e.g., spring value predicting fall),
the ratio product is nonsensical. The gate prevents this by falling back to the
direct analogue for cross-season cases.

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


def circular_day_of_year_distance(date1, date2):
    """Compute circular day-of-year distance between two dates (0-182)."""
    doy1 = date1.timetuple().tm_yday
    doy2 = date2.timetuple().tm_yday
    diff = abs(doy1 - doy2)
    return min(diff, 365 - diff)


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
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Compute circular day-of-year distance between last obs and target
        seasonal_distance = circular_day_of_year_distance(
            last_obs_date, target_end_date
        )

        if seasonal_distance <= 90:
            # Same season: apply ratio scaling
            if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
                ratio = analogue / pre_analogue
                prediction = recent * ratio
            else:
                # Fallback: direct analogue
                if analogue is not None:
                    prediction = analogue
                else:
                    # Mean of last 3 observations
                    last_n = min(3, len(df))
                    prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Cross-season: use direct 52-week analogue
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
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
