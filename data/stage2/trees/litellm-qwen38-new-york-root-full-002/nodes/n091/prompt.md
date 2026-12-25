# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "The ratio of last year's target-position value to last year's same-position-as-last-observation value encodes the expected seasonal growth rate. Multiplying the last observed value by this ratio scales it proportionally to the seasonal progression, adapting to both strong and weak seasons without a fixed floor.", "implementation_instructions": "1. Read ./input/task.json and ./input/history.csv. Parse dates. Sort history by date.\n2. Compute last_date, last_value from the final row. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21 (short-lag branch):\n   a. Find A_target: closest history row to (target_end_date - 364 days) within ±3 days, else ±7 days. If none, A_target = None.\n   b. Find A_base: closest history row to (last_date - 364 days) within ±3 days, else ±7 days. If none, A_base = None.\n   c. If A_target is not None and A_base is not None and A_base > 0:\n      ratio = A_target / A_base\n      forecast = last_value * ratio\n   d. Else (fallback to parent logic):\n      If A_target is not None and last_value < 0.5 * A_target: forecast = max(last_value, 0.4 * A_target)\n      Else: forecast = last_value\n4. If gap_days > 21 (long-lag branch): collect values at target_end_date - 364*k for k=1,2,3 within ±3 days. If at least one found, forecast = median. Else forecast = median of all history.\n5. Clip: forecast = max(0.0, forecast). Write {\"prediction\": forecast} to ./working/prediction.json.\n\nRequired inputs: task.json, history.csv. Fallback: if A_base is 0 or not found, use parent's floor logic. If history empty, forecast 0.", "rationale": "In the short_lag case, last year's value at the last_date position (2023-11-11) was 88 and at the target position (2023-11-25) was 178, giving a weekly growth ratio of 178/88≈2.02. The parent uses a fixed 0.4 multiplier on the absolute gap, which is the same regardless of how fast the season is progressing. The ratio approach yields 55×2.02≈111.3, adapting to the specific seasonal dynamics.", "title": "Ratio-scaled seasonal analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Short-lag branch (gap=14). A_target=178 (2023-11-25), A_base=88 (2023-11-11). Ratio=178/88≈2.023. Forecast=55×2.023≈111.3."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 344.4657142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag seasonal floor for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21 (short-lag branch):
   a. Find the seasonal analogue A: the history row whose date is closest to
      (target_end_date - 364 days). Use ±3 day tolerance. If no row found
      within ±3 days, widen to ±7 days. If still none, A = None.
   b. If A is not None and last_value < 0.5 * A:
      forecast = max(last_value, 0.4 * A)
   c. Else: forecast = last_value (persistence)
4. If gap_days > 21 (long-lag branch): multi-year seasonal median (same as parent).
5. Clip to max(0, forecast). Write prediction.json.

Rationale: When the last observed value is well below the seasonal analogue
(last year's same calendar position), the flu season is still ramping up and
pure persistence underestimates the target week. Applying a floor of 0.4× the
seasonal analogue when last_value < 0.5×analogue captures the expected seasonal
growth without overcommitting when the season is already at or above last
year's level. This is expected to reduce MAE on short-lag origins that fall in
the early-to-mid growth phase of the season.

Deterministic, no learned parameters, < 1 second runtime.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = history["date"].iloc[-1]
    last_value = float(history["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch with seasonal floor
        # Find seasonal analogue: closest row to (target_end_date - 364 days)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        diffs = (history["date"] - analogue_target).abs()

        # Try ±3 days first
        mask_3 = diffs <= pd.Timedelta(days=3)

        if mask_3.any():
            # Find the closest one within ±3 days
            idx = diffs[mask_3].idxmin()
            A = float(history.loc[idx, "admissions"])
        else:
            # Widen to ±7 days
            mask_7 = diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                idx = diffs[mask_7].idxmin()
                A = float(history.loc[idx, "admissions"])
            else:
                A = None

        if A is not None and last_value < 0.5 * A:
            forecast = max(last_value, 0.4 * A)
        else:
            forecast = last_value
    else:
        # Long-lag branch: multi-year seasonal median (same as parent)
        collected = []
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                collected.extend(history.loc[mask, "admissions"].tolist())

        if len(collected) >= 1:
            forecast = float(np.median(collected))
        else:
            forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
