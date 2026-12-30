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

sample_id: n016. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d000", "hypothesis": "An explicit decomposition of level, trend, and 52-week seasonality from the full history provides a more robust short-horizon forecast than a single-year ratio. Expected to reduce MAE on the 28 short-lag origins by capturing the seasonal shape and recent level simultaneously, rather than scaling one point by one ratio.", "implementation_instructions": "Steps: (1) Load history.csv and task.json as in parent. (2) Compute gap = (target_end_date - last_date).days. (3) If gap <= 60: compute h = round(gap / 7) (number of weekly steps to forecast). Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated' on the admissions series indexed by date. Call fit() then forecast(h). If h > 1, sum is not needed; forecast(h) returns the value at step h. (4) If gap > 60: use parent's annual analogue logic (find closest to target_end_date - 364 within 14 days; fallback to median). (5) Fallback: if HW fit raises an exception or produces non-finite values, fall back to parent's seasonal ratio logic (last_value * row_b/row_a). (6) Clamp to max(0, value). Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback for missing prerequisites: if fewer than 2 full seasonal cycles (< 104 rows), skip HW and use parent's ratio logic directly.", "rationale": "The parent scales the last value by a single-year ratio (701/462 in the short_lag case). With 111 rows spanning 2+ years, the seasonal pattern is estimable from multiple cycles, and a fitted model uses all that information rather than discarding it.", "title": "Holt-Winters additive seasonal exponential smoothing", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Forecast is finite, nonnegative, and greater than 347 (last observed value on 2024-11-09), reflecting the seasonal increase into late November as shown by 2023-11-25=701 vs 2023-11-11=462."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 370.82016812727045. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio adjustment for short-lag origins in weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days:
  - Find row_a: the observation closest to (last_date - 364 days) within 14 days
  - Find row_b: the observation closest to (target_end_date - 364 days) within 14 days
  - If both found and row_a admissions > 0:
    prediction = last_value * (row_b_admissions / row_a_admissions)
  - Otherwise: prediction = last_value (fallback to parent's short-lag behavior)
- If gap > 60 days: use the parent's annual analogue logic unchanged:
  - Find the observation closest to (target_end_date - 364 days) within 14 days
  - If found: use its value
  - Otherwise: use median of all observations

Applicability: The seasonal ratio captures the typical week-over-week change in
flu admissions at this time of year, rather than assuming flat persistence.
For long-lag origins, the annual analogue provides a seasonally-appropriate estimate.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, max_diff_days=14):
    """Find the row index in df whose date is closest to target_date within max_diff_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_diff_days:
        return idx
    return None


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
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: seasonal ratio adjustment
        # Find row_a: closest to (last_date - 364 days)
        row_a_target = last_date - pd.Timedelta(days=364)
        # Find row_b: closest to (target_end_date - 364 days)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                ratio = row_b_value / row_a_value
                prediction = last_value * ratio
            else:
                # Zero denominator fallback
                prediction = last_value
        else:
            # Either row not found, fallback to last value
            prediction = last_value
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        idx = find_closest(df, analogue_target, max_diff_days=14)

        if idx is not None:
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
