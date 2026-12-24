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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "More recent years' observations at the target's calendar position better reflect current reporting practices, population size, and healthcare access. Replacing the unweighted median with a recency-weighted average (weights 1.0, 0.7, 0.5 for k=1,2,3) reduces the influence of older, potentially less representative years and should improve accuracy on the 7 long-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as in the parent.\n2. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21: keep parent logic (persistence).\n4. If gap_days > 21 (long-lag branch):\n   a. For k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days. Find all history rows within ±3 days of candidate_date. Collect (value, k) pairs.\n   b. If at least one value collected: assign weights w_k = 1.0 / (1 + 0.3*(k-1)) for each collected value (so k=1→1.0, k=2→0.77, k=3→0.55). Compute weighted average = sum(value_i * w_i) / sum(w_i).\n   c. If no values found: forecast = median of all admissions in history (same fallback as parent).\n5. Clip to max(0, forecast). Write prediction.json.\nFallback: empty history gives 0. If denominator of weighted average is 0 (shouldn't happen if at least one value exists), fall back to unweighted mean.", "rationale": "In the long_lag fixed input, the seasonal branch collects values from 2023-11-18 (123) and 2022-11-20 (in history). The parent takes the unweighted median (average of two). The 2023 value is more likely to reflect current conditions than the 2022 value, so weighting it more heavily is expected to reduce error.", "title": "Long-lag recency-weighted seasonal average", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "k=1 finds 2023-11-18 (value 123, weight 1.0); k=2 finds 2022-11-20 (value X, weight 0.77). Weighted avg = (123 + 0.77*X)/1.77, which differs from parent's median (123+X)/2 by giving more weight to the 2023 value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 360.92857142857144. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal median for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21: forecast = last admissions value (persistence branch).
   This handles origins where the most recent observation is close to the target,
   making the last value the strongest signal.
4. Else (long-lag origins): for k = 1, 2, 3: compute candidate_date =
   target_end_date - 364*k days; find all history rows within +/-3 days of
   candidate_date; collect their admissions values.
5. If at least one value collected: forecast = median of collected values.
6. If no values found: forecast = median of all admissions in history.
7. Clip to max(0, forecast).
8. Write prediction.json. Fallback: empty history gives 0.

Rationale: For long-lag origins (e.g., 203 days), the parent's ratio scaling
uses recent peak-season values (March-April) to adjust a November target,
injecting noise. The multi-year seasonal median directly uses observations at
the target's calendar position from prior years, which is a more robust signal
and avoids cross-season ratio distortion.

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
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Persistence branch: use last observed value
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal branch: multi-year median at target's calendar position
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
