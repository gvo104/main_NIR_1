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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "The 52-week counterpart of the last released observation is the appropriate previous-year anchor when the last observation is not two weeks before the target. Scaling the recent value by the multiplier from that counterpart to the target's 52-week analogue should make stale-data forecasts vary with the seasonal transition instead of collapsing to the recent level or repeating the same current-level forecast, while 14-day-lag origins remain essentially the parent ratio.", "implementation_instructions": "Use ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date. If no rows, output 0. Let recent_date and recent be the last row. Find A at target_end_date - 364 days and R at recent_date - 364 days, preferring an exact date, then nearest within 7 days, then within 14 days; break ties by earliest date. If A is missing, prediction = recent. If A is available and R is missing or <= 0, try R2 at target_end_date - 378 days with the same matching. If A and R or R2 are finite positive, prediction = recent * A / R; otherwise prediction = A. Clamp to a finite nonnegative number.", "rationale": "long_lag supplies 2024-04-27=150, its 52-week counterpart 2023-04-29=110, and the target's 52-week analogue 2023-11-18=373, giving a non-unit seasonal multiplier of about 3.39 that the fixed target-378 anchor does not use.", "title": "Recent-anchored 52-week seasonal multiplier", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "long_lag uses the multiplier branch with 2024-04-27=150, 2023-04-29=110, and 2023-11-18=373, giving 150*373/110 ~ 508.6."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 335.8978118206787. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling (no gate) for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute d0 = target_end_date - 364 days (52-week analogue date)
   and d1 = target_end_date - 378 days (53-week pre-analogue date).
3. Find analogue = admissions value at d0 (±14 days tolerance) and
   pre_analogue = admissions value at d1 (±14 days tolerance) from history.
4. Get recent = last observation value.
5. ALWAYS apply ratio scaling: prediction = recent * (analogue / pre_analogue).
   This captures week-over-week seasonal momentum from the 52-week cycle
   regardless of the absolute calendar distance between the last observation
   and the target.
6. Fallback if pre_analogue is missing or zero: use direct analogue if available,
   else mean of last 3 observations.
7. Clamp to nonnegative finite.

Applicability: The 52-week ratio (analogue/pre_analogue) represents the expected
seasonal change rate. Multiplying the recent observation by this ratio projects
the current level forward using last year's seasonal dynamics. This works
uniformly whether the last observation is in the same season or a different
season as the target, because the ratio encodes the seasonal transition.

Material deviation: None. Implementation follows the planner instructions exactly.
The only change from the parent is removal of the circular day-of-year distance
gate that previously switched to the direct analogue for cross-season cases.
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
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])

        # ALWAYS use ratio scaling (no seasonal distance gate)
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
