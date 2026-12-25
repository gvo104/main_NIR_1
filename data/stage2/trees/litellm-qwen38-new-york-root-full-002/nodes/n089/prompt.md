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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Pure persistence ignores directional trends in the last few weeks. When the last 3 observations are strictly monotonic (all increasing or all decreasing), adding a small momentum term (0.25× the last step) captures the trend direction, reducing under-prediction during the rising phase of influenza seasons that dominate the 28 short-lag origins.", "implementation_instructions": "1. Read task.json and history.csv. 2. Compute gap_days; if > 21, use the parent's seasonal analogue logic (unchanged). 3. For the short-lag branch (gap_days ≤ 21): let v1, v2, v3 be the last 3 admissions values (oldest to newest). 4. If v1 < v2 < v3 (strictly increasing): forecast = v3 + 0.25*(v3 - v2). 5. If v1 > v2 > v3 (strictly decreasing): forecast = v3 - 0.25*(v2 - v3). 6. Otherwise (non-monotonic): forecast = v3 (persistence, same as parent). 7. If fewer than 3 rows exist: use the last available value (persistence). 8. Clip to nonnegative. Fallback: if history has < 3 rows, use the last value directly.", "rationale": "In the short_lag case, the last 3 values are 7, 15, 55 (strictly increasing). Pure persistence gives 55, but the accelerating trend suggests the next week is likely higher. A momentum adjustment of 0.25×(55−15)=10 yields 65, a mild upward correction that should reduce MAE on rising-phase origins without large over-prediction risk.", "title": "Momentum-adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "The last 3 observations are 7, 15, 55 (strictly increasing), so the momentum branch activates: forecast = 55 + 0.25*(55-15) = 65, not the persistence value 55."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 354.33469387755105. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal average for long-lag NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use persistence (last observed admissions value).
4. Else (long-lag branch):
   a. Compute analogue_date = target_end_date - 364 days.
   b. Find all rows where |date - analogue_date| <= 21 days.
   c. If at least one is found: forecast = mean of their admissions values.
   d. If none within ±21 days: fall back to closest observation within ±28 days
      (parent behavior); if none within ±28 days, use median of all admissions.
5. Clip to nonnegative.

Deviation from parent: In the long-lag branch, instead of using a single
closest observation, we average all observations within ±21 days of the
seasonal analogue date. This provides a more robust seasonal estimate by
pooling multiple years' data around the same calendar position, reducing
year-specific noise for the 7 long-lag origins (161-203 day gaps).

No learned parameters; fully deterministic; runs in <1 second.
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

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Persistence: use last observed value as forecast
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal analogue: find observations near (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()

        # Primary: mean of all observations within ±21 days
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        if mask_21.any():
            forecast = float(history.loc[mask_21, "admissions"].mean())
        else:
            # Fallback: closest within ±28 days (parent behavior)
            mask_28 = date_diffs <= pd.Timedelta(days=28)
            if mask_28.any():
                idx_A = date_diffs.idxmin()
                forecast = float(history["admissions"].iloc[idx_A])
            else:
                # No close analogue available; fall back to median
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
