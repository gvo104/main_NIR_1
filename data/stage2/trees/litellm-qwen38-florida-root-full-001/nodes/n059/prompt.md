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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "In long-lag origins (gap >= 100 days, 7 of 35), the parent uses the raw 1-year analogue. If this year's flu intensity differs from last year's, the raw analogue is biased. Scaling by a damped ratio of this year's recent average to last year's same-period average corrects for inter-annual intensity shifts. Expected effect: lower error on long-lag origins where the season is running at a different level than the prior year.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days. 3. If gap_days < 100: use the parent's logic unchanged (persistence-seasonal blend). 4. If gap_days >= 100: (a) Compute seasonal_value as the row closest to target_end_date - 364 days (within 21 days, else median). (b) Compute recent_avg = mean of last min(4, n) observations. (c) Find the 4 observations in history closest to (last_obs_date - 364 days) within 21 days; compute lastyear_avg = their mean. Fallback: if fewer than 2 such rows exist, set ratio = 1.0 (no scaling). (d) ratio = recent_avg / lastyear_avg. Clip ratio to [0.5, 2.0]. (e) damped_ratio = 1.0 + 0.5 * (ratio - 1.0). (f) prediction = seasonal_value * damped_ratio. 5. Safety: if not finite or negative, use median. Write to ./working/prediction.json.", "rationale": "In the long_lag case, the last observation (2024-04-27) is 266 while the same period last year (2023-04-29) is 137, a ratio of ~1.94. This suggests 2024 is running ~2x hotter than 2023. The raw 1-year analogue (652 at 2023-11-18) would under-predict if this intensity difference persists into fall. A damped ratio (0.5 damping) gives 652*1.47 ≈ 958, better tracking the elevated season.", "title": "Damped ratio-scaled seasonal for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Seasonal base = 652 (2023-11-18). Ratio = 266/137 ≈ 1.94, clipped to 2.0, damped to 1.5. Adjusted prediction = 652 * 1.5 = 978, which is > 652 (parent's prediction for this origin)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 386.4069841269841. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-seasonal blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Read target_end_date from task.json and history from history.csv (sorted by date).
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. persistence_value = admissions of the last observation row.
4. seasonal_value = admissions of the history row whose date is closest to
   (target_end_date - 364 days), provided that row is within 21 days of the
   analogue date; otherwise use the median of all admissions.
5. weight = max(0.0, 1.0 - gap_days / 90.0), giving full persistence weight
   for gap=0 and zero persistence weight for gap >= 90.
6. prediction = weight * persistence_value + (1.0 - weight) * seasonal_value.

Applicability: In short-lag origins (gap <= 30 days), the last observation is a
strong predictor and the blend is dominated by persistence. In long-lag origins
(gap >= 100 days), the last observation is stale and the 1-year seasonal analogue
dominates. The smooth linear weight transition avoids a hard threshold.

Fallbacks:
- If fewer than 5 rows, use median of all admissions.
- If no row within 21 days of the 1-year analogue, seasonal_value = median.
- If prediction is not finite or negative, use median of all admissions.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 5:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Compute gap_days
    last_obs_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_obs_date).days

    # Persistence value: last observation
    persistence_value = float(df["admissions"].iloc[-1])

    # Seasonal value: row closest to (target_end_date - 364 days)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - analogue_date).abs()
    closest_idx = date_diffs.idxmin()
    closest_date = df["date"].iloc[closest_idx]
    closest_diff_days = abs((closest_date - analogue_date).days)

    if closest_diff_days <= 21:
        seasonal_value = float(df["admissions"].iloc[closest_idx])
    else:
        seasonal_value = float(df["admissions"].median())

    # Compute weight: full persistence at gap=0, zero at gap>=90
    weight = max(0.0, 1.0 - gap_days / 90.0)

    # Blend
    prediction = weight * persistence_value + (1.0 - weight) * seasonal_value

    # Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
