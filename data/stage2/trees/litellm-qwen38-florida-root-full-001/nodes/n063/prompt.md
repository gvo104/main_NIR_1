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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "A single analogue week is noisy; averaging all observations within ±14 days of the seasonal target reduces variance in the long-lag seasonal component, yielding a more stable estimate of the seasonal level and lower MAE on the 7 long-lag origins.", "implementation_instructions": "Read task.json and history.csv as before. Compute gap = (target_end_date - last_date).days. If gap <= 60, use pure persistence (last_value) as in the parent. If gap > 60: compute seasonal_target = target_end_date - 364 days. Select all history rows whose dates fall within [seasonal_target - 14 days, seasonal_target + 14 days] (inclusive). If at least 2 such rows exist, set seasonal_component = mean of their admissions. If exactly 1 exists, set seasonal_component to that value. If 0 exist, set seasonal_component = median of all admissions. prediction = 0.5 * last_value + 0.5 * seasonal_component. Fallback: if history has < 2 rows, use the single value. Clamp prediction to >= 0. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed case the single analogue point (2023-11-18: 652) is one week's admissions. Adjacent weeks in the same seasonal phase (e.g. 2023-11-11, 2023-11-25) would provide a more robust seasonal signal and reduce the impact of any single-week spike or dip.", "title": "Long-lag multi-week seasonal average", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "the seasonal component is the mean of all history rows dated in [2023-11-04, 2023-12-02]; prediction = 0.5*266 + 0.5*that mean and must exceed 266 because the seasonal mean around late November 2023 (including the 652 at 2023-11-18) is well above 266."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
