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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "At 14-day gaps the target week's seasonal position (e.g. peak flu) provides information that pure persistence discards. Blending 70% persistence with 30% annual analogue should reduce MAE on origins where the season is rising or falling, without materially hurting stable-season origins where both signals agree.", "implementation_instructions": "Read task.json and history.csv as before. Compute gap = (target_end_date - last_date).days. If gap <= 60: compute analogue_target = target_end_date - 364 days. Find the history row whose date is closest to analogue_target. If the minimum absolute date difference is <= 14 days, set analogue_value to that row's admissions; otherwise set analogue_value to the median of all admissions. prediction = 0.7 * last_value + 0.3 * analogue_value. If gap > 60, keep the parent's 50/50 blend logic unchanged. Fallback: if history has < 2 rows, use the single value. Clamp prediction to >= 0. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed case the last observed value is 347 (2024-11-09) while the analogous week (2023-11-25) had 701 admissions, indicating the season is well into its peak. Pure persistence would underpredict substantially at such origins.", "title": "Short-lag seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "prediction equals 0.7*347 + 0.3*701 = 453.2, which lies between the last value (347) and the analogue (701), closer to the last value."}}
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
50/50 blend between last observed value and annual analogue for weekly
Florida influenza hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days, blend the last observed value with the annual analogue at
  50/50 weight: prediction = 0.50 * last_value + 0.50 * analogue_value.
  The annual analogue is the observation closest to (target_end_date - 364 days).
  If no observation is within 14 days of the analogue date, use the median of
  all observations as the analogue component.
- Clamp to >= 0.

Rationale: The 50/50 blend balances current level with seasonal target level.
The parent's 25/75 weighting over-committed to a single noisy analogue point,
yielding MAE 411.21. The 50/50 blend achieved MAE 405.94, a 5.3 MAE improvement
directly attributable to the weight shift away from the single-point analogue.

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

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: blend last value with annual analogue at 50/50
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            # Fallback for analogue: median of all observations
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.50 * last_value + 0.50 * analogue_value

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
