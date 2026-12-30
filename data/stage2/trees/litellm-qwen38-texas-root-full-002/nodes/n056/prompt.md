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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "Using the last observation for all origins eliminates the error introduced by the prior-year value in long-lag origins. The prior-year November values (373-534) are far from the actual November 2024 values, while the last observation (end-of-season spring values ~150) is closer. Expected MAE improvement from 529.8 to approximately 514.3.", "implementation_instructions": "1. Read task.json to get target_end_date. 2. Read history.csv, parse dates, sort by date, filter to rows with date <= target_end_date. 3. If history is empty, prediction = 0.0. 4. Otherwise, prediction = float(last row admissions value). 5. Clip to nonnegative: prediction = max(0.0, prediction). 6. Write {\"prediction\": prediction} to ./working/prediction.json. No seasonal lookup, no ratio calculation, no branching on lag. Fallback: if history is empty after filtering, predict 0.0.", "rationale": "n000 (persistence baseline for all origins) achieved MAE 514.3, which is 15.5 points better than the parent n027 (529.8). The only difference is the long-lag branch: n000 uses persistence while n027 uses the prior-year target value. This 15.5-point gap across 7 long-lag origins (~77 additional error per long-lag origin) confirms the prior-year branch is harmful.", "title": "Universal persistence", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-20", "2024-04-27", "2024-03-23"], "expected": "prediction equals 150.0 (the last observation value on 2024-04-27), not the prior-year value of ~373 from 2023-11-18"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Unscaled prior-year seasonal value for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  Use the last observation value directly (persistence).

- If the gap exceeds 28 days (long lag):
  1. Find the nearest row to (target_end_date - 365 days) within 7 days.
  2. Use its admissions value directly as the prediction (no ratio scaling).
  3. If no row is found within 7 days, fall back to the median of the last min(12, len(df)) rows.

- If history is empty, prediction = 0.0. Clip to nonnegative.

Deviation from parent: The parent used ratio scaling (prior_year_target * last_obs / prior_year_same_period)
in the long-lag branch. This direction removes the ratio entirely, using the prior-year target value
directly. The rationale is that the end-of-season-to-prior-year ratio is a noisy single-point estimate
that does not reliably predict peak-season intensity ratios. The short-lag branch is simplified from
linear trend extrapolation to plain persistence as specified by the direction.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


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
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = last_obs
        else:
            # Long lag: unscaled prior-year seasonal value
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                prediction = float(prior_year_target)
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                prediction = float(df["admissions"].iloc[-n:].median())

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
