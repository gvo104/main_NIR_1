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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "For long-lag origins (gap > 60 days), the most recent year's value at the target week is the most relevant analogue. Earlier years may reflect different virus strains, immunity levels, or public health interventions, making them less predictive. With only 83 rows, k=3 is unavailable and k=2 may be from a very different season. Expected effect: reduce variance in the 7 long-lag origin forecasts by removing unreliable earlier-year values.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Sort by date. Compute gap = (target_end_date - last_date).days. If gap > 60: compute analogue_target = target_end_date - 364 days. Find the closest observation to analogue_target within 14 days. If found: prediction = that observation's admissions value. Else: prediction = median of all observations. If gap <= 60: keep parent's short-lag logic unchanged (multi-year averaged seasonal ratio, fallback last_value). Clamp to max(0, prediction). Write to ./working/prediction.json.", "rationale": "The long_lag case has 83 rows starting 2022-10-01, so k=3 (target 2021-11) is unavailable. The k=2 analogue (2022-11) is from only the first season in the data and may not be representative. The calendar row 2023-11-18 (652) is the most recent and relevant analogue for the 2024-11-16 target.", "title": "Single-year (k=1) annual analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "analogue_target = 2024-11-16 - 364 = 2023-11-17; closest is 2023-11-18 (652); prediction = 652"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 391.07654057004015. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year averaged seasonal ratio and annual analogue for weekly Florida
influenza hospital admissions forecasting.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - For k=1,2,3: find row_a_k (closest observation to last_date - 364*k within
    14 days) and row_b_k (closest observation to target_end_date - 364*k within
    14 days).
  - If both found and row_a_k admissions > 0, record ratio_k = row_b_k / row_a_k.
  - Prediction = last_value * mean(ratios) if any ratios exist.
  - Fallback: last_value if no ratios found.
- If gap > 60 days (long-lag):
  - For k=1,2,3: find closest observation to (target_end_date - 364*k) within
    14 days.
  - Prediction = mean of all found analogue values.
  - Fallback: median of all observations if none found.
- Clamp to max(0, value).

Improvement over parent: Averages across up to 3 years of seasonal ratios
(short-lag) or annual analogues (long-lag) to reduce variance from a single
year's outlier. This is most beneficial when one year had an unusually mild
or severe flu season.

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
        # Short-lag: multi-year averaged seasonal ratio
        ratios = []
        for k in range(1, 4):  # k = 1, 2, 3
            row_a_target = last_date - pd.Timedelta(days=364 * k)
            row_b_target = target_end_date - pd.Timedelta(days=364 * k)

            idx_a = find_closest(df, row_a_target, max_diff_days=14)
            idx_b = find_closest(df, row_b_target, max_diff_days=14)

            if idx_a is not None and idx_b is not None:
                row_a_value = float(df.iloc[idx_a]["admissions"])
                row_b_value = float(df.iloc[idx_b]["admissions"])
                if row_a_value > 0:
                    ratios.append(row_b_value / row_a_value)

        if ratios:
            prediction = last_value * float(np.mean(ratios))
        else:
            # Fallback: no valid ratios found
            prediction = last_value
    else:
        # Long-lag: multi-year averaged annual analogue
        values = []
        for k in range(1, 4):  # k = 1, 2, 3
            analogue_target = target_end_date - pd.Timedelta(days=364 * k)
            idx = find_closest(df, analogue_target, max_diff_days=14)
            if idx is not None:
                values.append(float(df.iloc[idx]["admissions"]))

        if values:
            prediction = float(np.mean(values))
        else:
            # Fallback: median of all observations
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
