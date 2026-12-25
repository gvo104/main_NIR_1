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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "Widening the seasonal position search from ±3 days to ±7 days captures adjacent weekly observations at the target's calendar position, yielding 2-3 data points per year instead of exactly 1. This reduces variance in the seasonal estimate and should improve accuracy on the 7 long-lag origins where a single point is noisy.", "implementation_instructions": "In the long-lag branch (gap_days > 21), change the mask condition from diffs <= pd.Timedelta(days=3) to diffs <= pd.Timedelta(days=7). All other logic (recency weights for k=1,2,3, weighted average, fallback to median) remains unchanged. Required inputs: history.csv, task.json. Fallback: if no values are found within ±7 days for any k, use the overall median of all admissions (same as parent).", "rationale": "In the long_lag fixed input, the k=1 candidate date is 2023-11-18 (value 123). With the parent's ±3-day window, only this single point is captured. The calendar shows neighboring weeks 2023-11-11 (88) and 2023-11-25 (178) are within 7 days, providing additional signal about the seasonal level at that position.", "title": "Widen long-lag seasonal search window to ±7 days", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "The k=1 search centered on 2023-11-18 with the widened ±7-day window captures this date (value 123) plus adjacent weeks, contributing multiple data points at weight 1.0 to the weighted average instead of only the single point the parent captures."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 359.46956521739133. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag recency-weighted seasonal average for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_date).days.
3. If gap_days <= 21: forecast = last admissions value (persistence branch).
4. If gap_days > 21 (long-lag branch):
   a. For k = 1, 2, 3: compute candidate_date = target_end_date - 364*k days.
      Find all history rows within +/-3 days of candidate_date.
      Collect (value, weight) pairs where weight = 1.0 / (1 + 0.3*(k-1)).
      This gives weights: k=1 -> 1.0, k=2 -> ~0.769, k=3 -> ~0.556.
   b. If at least one value collected: forecast = weighted average =
      sum(value_i * w_i) / sum(w_i).
   c. If no values found: forecast = median of all admissions in history.
5. Clip to max(0, forecast).
6. Write prediction.json. Fallback: empty history gives 0.

Rationale: More recent years' observations at the target's calendar position
better reflect current reporting practices, population size, and healthcare
access. Replacing the unweighted median with a recency-weighted average
reduces the influence of older, potentially less representative years and
should improve accuracy on long-lag origins.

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
        # Long-lag branch: recency-weighted seasonal average
        collected = []  # list of (value, weight) tuples
        for k in range(1, 4):
            candidate_date = target_end_date - pd.Timedelta(days=364 * k)
            diffs = (history["date"] - candidate_date).abs()
            mask = diffs <= pd.Timedelta(days=3)
            if mask.any():
                weight = 1.0 / (1.0 + 0.3 * (k - 1))
                for val in history.loc[mask, "admissions"].tolist():
                    collected.append((float(val), weight))

        if len(collected) >= 1:
            total_weight = sum(w for _, w in collected)
            if total_weight > 0:
                forecast = sum(v * w for v, w in collected) / total_weight
            else:
                # Shouldn't happen if at least one value exists, but guard
                forecast = float(np.mean([v for v, _ in collected]))
        else:
            # No seasonal matches found; fall back to overall median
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
