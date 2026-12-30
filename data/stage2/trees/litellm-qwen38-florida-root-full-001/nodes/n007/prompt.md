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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "For short-lag origins (gap <= 60 days), scaling the last observed value by the ratio of last year's admissions at the target week to last year's admissions at the current week captures the expected seasonal trajectory over the forecast horizon. Expected effect: lower MAE on the 28 short-lag origins by accounting for the typical week-over-week change in flu admissions at this time of year, rather than assuming flat persistence.", "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute gap. 3. If gap <= 60: find row_a = observation closest to (last_date - 364 days) within 14 days; find row_b = observation closest to (target_end_date - 364 days) within 14 days. If both found and row_a admissions > 0: ratio = row_b_admissions / row_a_admissions; prediction = last_value * ratio. If either not found or row_a is 0: prediction = last_value (fallback to parent). 4. If gap > 60: use parent's annual analogue logic unchanged. 5. Clamp to >= 0. 6. Write prediction.json. Fallback for zero denominator: if row_a admissions == 0, use last_value directly.", "rationale": "The parent uses the raw last value for short-lag, discarding the seasonal momentum signal. In the short_lag fixed input, last value is 347 (2024-11-09) while last year's ratio from 2023-11-11 (462) to 2023-11-25 (701) is 1.52, suggesting flu was accelerating. A ratio-adjusted forecast (~526) better reflects the expected ramp-up than a flat 347.", "title": "Seasonal ratio adjustment for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Prediction equals 347 * (701/462) ≈ 526.5, using last value 347 (2024-11-09), ratio numerator 701 (2023-11-25), ratio denominator 462 (2023-11-11)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Naive Last Value with annual analogue fallback for weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (captures current level and momentum).
- If gap > 60 days, fall back to the annual analogue: find the observation
  closest to (target_end_date - 364 days) in history and use its value.
- If no observation is within 14 days of the analogue date, use the median
  of all observations as a final fallback.

Applicability: Works well for short-lag origins where recent data reflects
the current seasonal phase. For long-lag origins (data ends months before
target), the annual analogue provides a seasonally-appropriate estimate.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = df.iloc[-1]["admissions"]

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = float(last_value)
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            prediction = float(df.iloc[idx]["admissions"])
        else:
            # Final fallback: median of all observations
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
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
