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

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "A 52-week seasonal point becomes less reliable as the calendar gap from the last observation grows; blending it toward persistence with weight 14/(14+lag) should reduce MAE, especially for the seven long-lag origins, while retaining some seasonal signal for short leads.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date. If empty, write prediction 0. Let last_date and last_val. Compute t52 = target_end_date - 364 days. Find nearest row within 14 days using pandas DatetimeIndex.get_indexer method='nearest'; if missing, set y52 = last_val. Compute lag_days = (target_end_date - last_date).days; if not finite or negative, use task.get('target_lag_days', 14); set lag_days = max(0, lag_days). weight = 14 / (14 + lag_days). pred = (1 - weight) * last_val + weight * y52. If pred is nonfinite or negative, set pred = 0. Write ./working/prediction.json.", "rationale": "Ancestor persistence MAE 6333 beats selected parent MAE 9214; long_lag has target_lag_days=203, last 2024-04-27=2337 and 52-week 2023-11-18=3422, so a long-lag shrinkage toward persistence is supported.", "title": "Lag-decayed persistence and seasonal blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "lag_days = 203 gives weight = 14/217 = 2/31; prediction = (29/31) * 2337 + (2/31) * 3422 = 2407.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive (52-week lag) forecaster for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute target_52w = target_end_date - 364 days (52 weeks).
  3. Find the row in history whose date is closest to target_52w using
     pandas DatetimeIndex.get_indexer with method='nearest'.
  4. If the closest date is within 14 days of target_52w, use its admissions
     value as the prediction.
  5. Otherwise (no observation within 14 days, including sparse-history cases
     where the closest point is >21 days away), fall back to persistence:
     the last observation's value.
  6. Clamp prediction to max(0, value).
  7. Write to ./working/prediction.json.

Rationale: The parent's ratio-to-centered-MA seasonal index estimation uses
a 52-week MA on ~83 rows, yielding only ~31 valid ratio points spread across
52 ISO weeks. Most weeks have 0-1 ratios, so the "averaged" indices are
essentially single noisy observations. The persistence baseline (6333 MAE)
already beats the parent (7181 MAE), confirming that the added seasonal
complexity is net-negative. A direct 52-week lag lookup uses the actual
observed value from the same calendar position last year with no intermediate
estimation step, eliminating that noise.
"""

import json
import os
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    # Compute target 52 weeks ago (364 days = exactly 52 weeks)
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find closest observation to target_52w
    prediction = None
    if n > 0:
        idx = dates.get_indexer([target_52w], method="nearest")[0]
        if idx is not None and 0 <= idx < n:
            ref_date = dates[idx]
            ref_val = values[idx]
            diff_days = abs((ref_date - target_52w).days)
            if diff_days <= 14:
                prediction = ref_val

    # Fallback: persistence (last observation value)
    if prediction is None:
        prediction = values[-1]

    # Clamp to non-negative finite value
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
