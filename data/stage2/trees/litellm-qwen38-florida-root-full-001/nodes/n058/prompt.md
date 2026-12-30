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

sample_id: n058. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d000", "hypothesis": "In short-lag origins (gap=14 days, 28 of 35), flu admissions often exhibit short-term momentum (accelerating or decelerating seasons). Replacing the single last observation with last_value + 0.3*(last_value - prev_value) captures immediate directional change, reducing MAE when the season is trending. Expected effect: lower error on origins where the last 2 weeks show a consistent direction.", "implementation_instructions": "1. Read task.json and history.csv as in the parent. 2. Compute gap_days as before. 3. If gap_days <= 30: compute momentum_value = last_value + 0.3 * (last_value - prev_value), where prev_value is the second-to-last observation. Fallback: if n_rows < 2, use last_value. If prev_value is 0, use last_value (avoid division issues). 4. If gap_days > 30: use last_value as persistence (unchanged from parent). 5. Compute seasonal_value exactly as in the parent (closest row to target_end_date - 364 days, within 21 days, else median). 6. weight = max(0.0, 1.0 - gap_days / 90.0). 7. prediction = weight * momentum_value + (1 - weight) * seasonal_value. 8. Safety: if not finite or negative, use median. Write to ./working/prediction.json.", "rationale": "The short_lag recent rows show a sharp uptrend: 101 (2024-11-02) then 347 (2024-11-09). The parent uses only the last value (347) as persistence. A momentum term (0.3 * 246 = 74) would push the persistence estimate to ~421, better tracking the accelerating season. Since 28/35 origins are short-lag, even a small improvement here dominates the overall MAE.", "title": "Momentum-adjusted persistence for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "Momentum component = 347 + 0.3*(347-101) = 420.8, which is greater than the parent's persistence value of 347. The final prediction should be > 0.844*347 + 0.156*seasonal (parent's value)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
