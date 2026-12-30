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

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "Averaging the seasonal ratio (short-lag) or annual analogue value (long-lag) across all available years reduces variance in the estimate compared to using a single year. Expected benefit is most pronounced when one year's ratio is an outlier due to an unusually mild or severe flu season.", "implementation_instructions": "Steps: (1) Load history.csv and task.json. (2) Compute gap. (3) If gap <= 60: For k=1,2,...: compute row_a_k = closest observation to (last_date - 364*k) within 14 days; row_b_k = closest observation to (target_end_date - 364*k) within 14 days. If both found and row_a_k > 0, record ratio_k = row_b_k / row_a_k. Stop when no more years can be found (max k=3). If at least one ratio exists, prediction = last_value * mean(ratios). Fallback: if zero ratios, use last_value. (4) If gap > 60: For k=1,2,...: find closest observation to (target_end_date - 364*k) within 14 days. Collect values. If at least one found, prediction = mean(values). Fallback: median of all observations. (5) Clamp to max(0, value). Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback for zero denominators: skip that year's ratio if row_a_k == 0.", "rationale": "The parent uses only the most recent year's ratio (row_b/row_a). The history extends back to 2022-10-01, providing a second year of data for ratio computation. In the long_lag case, the 2023-11-18 value (652) can be cross-checked against the 2022 analogue.", "title": "Multi-year averaged seasonal ratio and annual analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Prediction equals the mean of available annual analogue values (closest to target_end_date minus k*364 days). With 2023-11-18=652 as the primary analogue, prediction is finite, nonnegative, and within [min_analogue, max_analogue] of the collected values."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
