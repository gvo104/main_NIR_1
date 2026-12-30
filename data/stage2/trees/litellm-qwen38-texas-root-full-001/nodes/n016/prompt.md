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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "The single 52-week seasonal analogue with a 14-day matching tolerance is the dominant predictor for this series. The parent's regression from 470.77 to 739.03 came from tightening tolerance to 7 days (increasing fallbacks to the poor mean-of-last-3 strategy) and averaging with the 104-week analogue (introducing cross-year bias when flu intensity varies between seasons). Reverting to the single 52-week analogue with 14-day tolerance should recover the grandparent's 470.77 MAE.", "implementation_instructions": "1. Read task.json to get target_end_date and issue_date. 2. Read history.csv, parse dates, sort by date, filter to rows on or before issue_date. 3. If history is empty, predict 0. 4. Compute d0 = target_end_date minus 364 days (exactly 52 weeks). 5. Find the history row whose date is closest to d0 within 14 days (absolute calendar difference). Use its admissions value as the prediction. 6. If no row is within 14 days of d0, compute the mean of the last 4 observations (or fewer if less than 4 rows exist). 7. Clamp prediction to be finite and nonnegative. 8. Write to ./working/prediction.json. Required inputs: ./input/history.csv, ./input/task.json. Fallback: mean of last 4 observations; if history empty, predict 0.", "rationale": "n002 achieved MAE 470.77 using a single 52-week analogue with 14-day tolerance; n007 (the parent) degraded to 739.03 by adding a 104-week analogue and tightening tolerance to 7 days, causing more fallbacks and cross-year averaging bias.", "title": "52-Week Analogue with 14-Day Tolerance", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11"], "expected": "The 52-week analogue date is 2023-11-23; the closest history row within 14 days is 2023-11-25 (2 days away, value 534), so the prediction equals 534."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 739.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-Season Analogue Average for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. We compute two analogue dates:
- d0 = target_end_date - 364 days (52-week / 1-year analogue)
- d1 = target_end_date - 728 days (104-week / 2-year analogue)

For each analogue date, we find the history row at exactly that date or the closest
row within 7 days. If both values are found, we average them to reduce variance
from year-to-year intensity fluctuations. If only one is found, we use that value.
Fallback: mean of last 3 observations if neither analogue is found.
Final fallback: 0 if history is empty.

Applicability: Best when the history spans at least one full year prior to the
target date. The 7-day tolerance is tighter than the parent's 14-day tolerance,
reducing the chance of matching a row from a different part of the seasonal curve.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=7):
    """Find the admissions value at target_date or nearest within tolerance_days.

    Returns the float value if found, None otherwise.
    """
    # Look for exact date match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Find closest row within tolerance
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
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
        # Compute the 104-week analogue date (728 days = exactly 104 weeks)
        d1 = pd.Timestamp(target_end_date - timedelta(days=728))

        v1 = find_analogue_value(df, d0, tolerance_days=7)
        v2 = find_analogue_value(df, d1, tolerance_days=7)

        if v1 is not None and v2 is not None:
            prediction = (v1 + v2) / 2.0
        elif v1 is not None:
            prediction = v1
        elif v2 is not None:
            prediction = v2
        else:
            # Fallback: mean of last 3 observations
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
