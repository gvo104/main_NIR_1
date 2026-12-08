# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "For long-lag origins (gap > 60 days), the last observation is from a different flu season (spring) while the 52-week seasonal point is from the same season (winter) as the target. The parent's weight 14/(14+lag)≈0.06 gives 94% weight to the irrelevant spring value. Raising the minimum seasonal weight to 0.5 when a valid seasonal point exists should substantially reduce MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val. 4. Compute t52 = target_end_date - 364 days; find nearest observation within 14 days → y52. If unavailable, set y52 = last_val. 5. Compute lag_days = (target_end_date - last_date).days, clamped to ≥0. 6. Compute base_weight = 14.0/(14.0 + lag_days). 7. If lag_days > 60 and y52 != last_val (i.e., a distinct seasonal point was found), set weight = max(base_weight, 0.5). Otherwise weight = base_weight. 8. pred = (1.0 - weight) * last_val + weight * y52. 9. Clamp to non-negative finite. Write to ./working/prediction.json.", "rationale": "In the long_lag case, last_val=2337 (2024-04-27, spring tail) while y52=3422 (2023-11-18, winter peak). The parent predicts 0.935*2337+0.065*3422≈2407, dominated by the stale spring value. A 50/50 blend gives 2880, and pure seasonal gives 3422—both closer to the expected winter flu level.", "title": "Seasonal-dominant weight for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "prediction > 2800, since the revised weight max(0.065, 0.5)=0.5 shifts the blend toward y52=3422, giving 0.5*2337+0.5*3422≈2880"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5509.992021813618. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-decayed persistence and seasonal blend for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute t52 = target_end_date - 364 days (52 weeks).
  4. Find the nearest observation to t52 using pandas get_indexer method='nearest'.
     If the nearest observation is within 14 days of t52, use its value as y52.
     Otherwise, set y52 = last_val (persistence fallback for seasonal component).
  5. Compute lag_days = (target_end_date - last_date).days.
     If not finite or negative, use task.get('target_lag_days', 14).
     Clamp to max(0, lag_days).
  6. Compute weight = 14 / (14 + lag_days).
     This gives weight=1 (full seasonal) when lag=0, and weight→0 (full persistence) as lag→∞.
  7. pred = (1 - weight) * last_val + weight * y52.
  8. Clamp to non-negative finite value. Write to ./working/prediction.json.

Rationale: The 52-week seasonal point becomes less reliable as the calendar gap from
the last observation grows. Blending toward persistence with weight 14/(14+lag)
reduces MAE for long-lag origins while retaining seasonal signal for short leads.
The parent (pure seasonal naive with 14-day threshold) has MAE 9214; the ancestor
persistence baseline has MAE 6333. This blend should perform better than both by
adapting to the staleness of available data.
"""

import json
import os
import math
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute 52-week target
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find nearest observation to target_52w
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Compute blend weight
    weight = 14.0 / (14.0 + lag_days)

    # Blend
    pred = (1.0 - weight) * last_val + weight * y52

    # Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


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
