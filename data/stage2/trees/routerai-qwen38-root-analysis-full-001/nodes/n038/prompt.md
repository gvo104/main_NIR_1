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

sample_id: n038. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d000", "hypothesis": "For origins where the last observation lags target_end_date by more than 28 days, the history still contains observations from the same calendar period last year. Using the nearest observation to (target_end_date - 364d) as the base prediction, optionally ratio-adjusted by the current-to-prior-year level, should substantially reduce error on the 7 long-lead origins compared to persistence on a stale spring value.", "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28: use the parent's short-lead logic unchanged (ratio-adjusted seasonal naive with 52-week reference and clipped scale). 4. If lag_days > 28 (long-lead branch): a. Compute t52 = target_end_date - 364 days. b. Find the nearest observation to t52 in history within 21 days. Call it y52. c. If found: compute l52 = last_date - 364 days, find nearest observation to l52 within 21 days (ylead). If ylead exists and ylead > 0, scale = clip(last_val / ylead, 0.5, 2.0), prediction = y52 * scale. If ylead not found, prediction = y52. d. If y52 not found (no observation within 21 days of t52): prediction = last_val (fallback to persistence). 5. Clamp to max(0, prediction). Write to ./working/prediction.json. Fallback: if history is empty, write 0.0. If no observation within 21 days of t52, fall back to last_val.", "rationale": "The long_lag fixed input has last observation 2024-04-27 (2337) but target 2024-11-16; the calendar_rows confirm 2023-11-18 exists with value 3422. The parent's long-lead branch returns last_val (2337), which is an April value used for a November target — a clear seasonal mismatch. The 7 long-lead origins (lags 161-203 days) likely dominate the parent's MAE.", "title": "Same-season reference for long-lead forecasts", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-23"], "expected": "The forecast enters the long-lead branch (lag=203>28) and uses the observation at 2023-11-18 (3422) as the seasonal base rather than last_val (2337). Prediction should be in the range [2500, 4500], clearly above the parent's output of 2337."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6349.601390816773. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted seasonal naive for short-lead (<=28 day) forecasts of weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute lag_days = (target_end_date - last_date).days.
     If lag_days is not finite or negative, use task.get('target_lag_days', 14).
  3. If lag_days <= 28 (short lead):
     a. t52 = target_end_date - 364 days; l52 = last_date - 364 days.
     b. Find nearest observation to t52 (within 14 days) -> y52.
     c. Find nearest observation to l52 (within 14 days) -> ylead.
     d. If both exist and ylead > 0: scale = clip(last_val / ylead, 0.5, 2.0); pred = y52 * scale.
     e. Otherwise: pred = last_val.
  4. If lag_days > 28: pred = last_val.
  5. Clamp to max(0, pred). Write to ./working/prediction.json.

Rationale: The parent uses a pure 52-week seasonal naive (value at target-364d).
This direction adds a level-ratio adjustment: if the current season's level
differs from last year's (captured by last_val / ylead), we scale the prior-year
target-week value by that ratio. This should improve forecasts when the current
season is running higher or lower than the same period last year.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute lag_days
    lag_days = (target_end_date - last_date).days

    # If lag_days is not finite or negative, use fallback
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)

    prediction = None

    if lag_days <= 28:
        # Short-lead branch: ratio-adjusted seasonal naive
        t52 = target_end_date - pd.Timedelta(days=364)
        l52 = last_date - pd.Timedelta(days=364)

        # Find nearest observation to t52
        y52 = None
        idx_t52 = dates.get_indexer([t52], method="nearest")[0]
        if idx_t52 is not None and 0 <= idx_t52 < n:
            ref_date_t52 = dates[idx_t52]
            diff_t52 = abs((ref_date_t52 - t52).days)
            if diff_t52 <= 14:
                y52 = values[idx_t52]

        # Find nearest observation to l52
        ylead = None
        idx_l52 = dates.get_indexer([l52], method="nearest")[0]
        if idx_l52 is not None and 0 <= idx_l52 < n:
            ref_date_l52 = dates[idx_l52]
            diff_l52 = abs((ref_date_l52 - l52).days)
            if diff_l52 <= 14:
                ylead = values[idx_l52]

        # Apply ratio adjustment if both values are available and ylead > 0
        if y52 is not None and ylead is not None and ylead > 0:
            scale = last_val / ylead
            scale = max(0.5, min(2.0, scale))
            prediction = y52 * scale
        else:
            prediction = last_val
    else:
        # Long-lead branch: persistence
        prediction = last_val

    # Clamp to non-negative finite value
    if prediction is None or not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    prediction = float(prediction)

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
