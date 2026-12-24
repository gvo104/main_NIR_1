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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "For the 7 long-lag origins, the parent's ratio scaling uses values from a different season (e.g., April peak) to adjust a November target, injecting noise. Replacing the single analogue + ratio with the median of all available years' observations at the target's calendar position is more robust to single-year outliers and avoids cross-season ratio distortion.", "implementation_instructions": "1. Read task.json and history.csv. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 21: forecast = last admissions value (persistence branch). 4. Else: for k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days; find all history rows within +/-3 days of candidate_date; collect their admissions values. 5. If at least one value collected: forecast = median of collected values. 6. If no values found: forecast = median of all admissions in history. 7. Clip to max(0, forecast). 8. Write prediction.json. Fallback: empty history gives 0. Deterministic, no learned parameters, <1 second runtime.", "rationale": "In the long_lag fixed input, the recent rows are from March-April 2024 (peak flu, values 357-411) while the target is November 2024; the parent's ratio would divide peak-season values by last year's peak-season values, which has no reliable relationship to November intensity. The calendar row 2023-11-18 (123) is a much more direct signal.", "title": "Multi-year seasonal median for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "gap = 203 days > 21, so the method enters the seasonal branch. It searches for observations near 2023-11-18 (target - 364d) and finds 123; it also searches near 2022-11-20 (target - 728d) which should exist in history. The forecast is the median of those November values, not the April peak values (163, 217, 366) that the parent would use in its ratio."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 461.78246111290366. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-scaled annual analogue for NY influenza hospital admissions.

Mechanism:
1. Find the annual analogue A: the observation closest to (target_end_date - 364 days).
2. Compute a ratio R = mean(last 4 recent values) / mean(corresponding last-year values),
   where corresponding last-year values are observations within +/-3 days of
   (recent_date - 364 days).
3. If at least 2 corresponding values are found and their mean > 0, forecast = R * A.
   Otherwise, forecast = A (unadjusted analogue).
4. If no observation is within 28 days of the analogue date, use the median of all
   admissions as A instead.
5. Clip to nonnegative.

This adjusts the seasonal analogue for year-over-year intensity changes,
improving over the unadjusted analogue when the current season deviates
from last year's level. No learned parameters; fully deterministic.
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

    # Step 2: Compute annual analogue
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - target_analogue_date).abs()
    idx_A = date_diffs.idxmin()
    A = float(history["admissions"].iloc[idx_A])

    # Step 5 fallback: if no observation within 28 days of analogue date, use median
    if date_diffs.min() > pd.Timedelta(days=28):
        A = float(history["admissions"].median())

    # Step 3: Compute ratio R
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]
    recent_vals = recent["admissions"].values.astype(float)

    corresponding_vals = []
    for i in range(n_recent):
        row_date = history["date"].iloc[len(history) - n_recent + i]
        target_date = row_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_date).abs()
        min_diff = diffs.min()
        if min_diff <= pd.Timedelta(days=3):
            idx_match = diffs.idxmin()
            corresponding_vals.append(float(history["admissions"].iloc[idx_match]))

    # Step 4: Apply ratio if conditions met
    if len(corresponding_vals) >= 2 and np.mean(corresponding_vals) > 0:
        R = np.mean(recent_vals) / np.mean(corresponding_vals)
        forecast = R * A
    else:
        forecast = A

    # Step 6: Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Step 7: Write output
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
