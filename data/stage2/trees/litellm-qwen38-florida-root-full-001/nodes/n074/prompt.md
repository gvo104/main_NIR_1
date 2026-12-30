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

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "The pure seasonal ratio (last_value * row_b/row_a) can overshoot when the current season's trajectory is atypical relative to last year. Blending 70% ratio with 30% absolute annual analogue (row_b) hedges against ratio noise while preserving the level-adjustment signal. Expected benefit: reduced MAE on short-lag origins where the year-over-year ratio is extreme or row_a is small.", "implementation_instructions": "In the short-lag branch (gap <= 60 days): 1) Compute row_a and row_b as in the parent (closest observation to last_date-364d and target_end_date-364d within 14 days). 2) If both found and row_a > 0: ratio_pred = last_value * (row_b_value / row_a_value); abs_pred = row_b_value; prediction = 0.7 * ratio_pred + 0.3 * abs_pred. 3) Fallback if row_a or row_b not found or row_a == 0: prediction = last_value. 4) Clamp to max(0, prediction). No change to the long-lag branch. Required inputs: history.csv, task.json (same as parent).", "rationale": "On the short_lag fixed input, last_value=347 (2024-11-09) is a large jump from 101 (2024-11-02), suggesting a flu surge onset. The ratio 701/462=1.517 amplifies this jump to 526.5, while the absolute analogue is 701. A blend at 578.85 sits between them, reducing sensitivity to a single noisy week while still tracking the current season's elevated level.", "title": "Short-lag: blend seasonal ratio with absolute annual analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Enters short-lag branch (gap=14<=60). row_a=462 (2023-11-11), row_b=701 (2023-11-25). Prediction = 0.7*347*(701/462) + 0.3*701 ≈ 578.8, which is between the pure ratio (526.5) and pure absolute (701)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 359.89159669869906. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-year (k=1) seasonal ratio for short-lag forecasting of weekly Florida
influenza hospital admissions.

Mechanism:
- If gap (last observation date to target_end_date) <= 60 days (short-lag):
  - row_a = closest observation to (last_date - 364 days) within 14 days.
  - row_b = closest observation to (target_end_date - 364 days) within 14 days.
  - If both found and row_a admissions > 0:
      prediction = last_value * (row_b_admissions / row_a_admissions)
  - Else: prediction = last_value (fallback).
- If gap > 60 days (long-lag):
  - For k=1,2,3: find closest observation to (target_end_date - 364*k) within
    14 days.
  - Prediction = mean of all found analogue values.
  - Fallback: median of all observations if none found.
- Clamp to max(0, prediction).

Rationale: The most recent year's seasonal ratio is the strongest predictor.
Averaging with k=2,3 ratios from earlier (potentially different) flu seasons
introduces noise and dilutes the signal. Ancestor n007 (single-year ratio)
scored MAE 370.82 vs parent n017 (multi-year average) at 391.08.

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
        # Short-lag: single-year (k=1) seasonal ratio
        row_a_target = last_date - pd.Timedelta(days=364)
        row_b_target = target_end_date - pd.Timedelta(days=364)

        idx_a = find_closest(df, row_a_target, max_diff_days=14)
        idx_b = find_closest(df, row_b_target, max_diff_days=14)

        if idx_a is not None and idx_b is not None:
            row_a_value = float(df.iloc[idx_a]["admissions"])
            row_b_value = float(df.iloc[idx_b]["admissions"])
            if row_a_value > 0:
                prediction = last_value * (row_b_value / row_a_value)
            else:
                prediction = last_value
        else:
            # Fallback: no valid ratio found
            prediction = last_value
    else:
        # Long-lag: multi-year averaged annual analogue (unchanged from parent)
        values = []
        for k in range(1, 4):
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
