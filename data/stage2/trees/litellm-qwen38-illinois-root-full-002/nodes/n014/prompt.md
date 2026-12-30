# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "When the current flu season's intensity differs from last year's, the raw analogue is systematically biased. Scaling the target's analogue by the ratio of the most recent observation to its own analogue corrects for this drift. Expected to reduce MAE primarily on the 28 short-lag origins where the last observation shares the target's season position.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute analogue_date = target_end_date - 365 days; find the closest row within 42 days; call its value A. 3. Compute target_lag = (target_end_date - last_obs_date).days. 4. If target_lag <= 56: find the last observation's own analogue (last_obs_date - 365, closest row within 42 days); call its value B. 5. If B > 0: ratio = last_obs_value / B; clamp ratio to [0.2, 5.0]; prediction = A * ratio. 6. If B == 0 or no valid analogue for the last observation: prediction = A (raw analogue). 7. If target_lag > 56: prediction = A (no ratio correction; the last observation is in a different season). 8. Fallback: if no analogue A exists within 42 days, use the last observation value. 9. Clamp to max(0, prediction); ensure finite.", "rationale": "In the short_lag fixed input, the last observation (2024-11-09: 34) is only 63% of its own analogue (2023-11-11: 54), indicating the 2024 season is running well below 2023 at this calendar position. The parent's raw analogue prediction of 102 (from 2023-11-25) over-predicts because it ignores this intensity gap.", "title": "Analogue with year-over-year ratio correction", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Last obs 2024-11-09=34, its analogue 2023-11-11=54, ratio=34/54≈0.63. Target analogue 2023-11-25=102. Prediction ≈ 102×0.63 ≈ 64, which is below the parent's 102."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 450.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue (Seasonal Naive) for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute analogue_date = target_end_date - 365 days.
- Find the row in history whose date is closest to analogue_date (minimum absolute day difference).
- Set prediction = admissions value of that row.
- Fallback: if no row exists within 42 days of analogue_date (e.g., very short history),
  use the last observation as prediction.
- Clamp to max(0, prediction).

Rationale: The seasonal pattern is the dominant structure in weekly flu admissions.
Using last year's value at the target's calendar position captures it directly
without the slope noise that causes linear trend extrapolation to over-shoot.
The parent (linear trend) scores MAE 308.63, worse than the persistence baseline (275.23).
History spans 83-138 rows (1.5-2.6 years), so a year-over-year analogue is always available.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Compute analogue date: one year before target
    analogue_date = target_end_date - pd.Timedelta(days=365)

    # Find closest observation to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        prediction = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        prediction = float(df["admissions"].iloc[-1])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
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
