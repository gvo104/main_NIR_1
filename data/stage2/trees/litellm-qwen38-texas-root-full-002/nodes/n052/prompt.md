# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "For long-lag origins (161-203 days stale), the prior-year same-period value is a far better predictor of the target week than the stale last observation. Shifting the blend from 90/10 to 30/70 (persistence/seasonal) should reduce MAE on the 7 long-lag origins where the last observation is 5+ months old and from a different season.", "implementation_instructions": "Same structure as parent. Read task.json and history.csv, filter to date <= target_end_date, sort by date. If no rows, prediction=0. Compute lag = (target_end_date - last_date).days. If lag <= 28: prediction = last_admissions (unchanged). If lag > 28: compute anchor = target_end_date - 365 days. Find nearest row to anchor within 14 days (tie-break: earlier date). If found, seasonal = that row's admissions; else seasonal = last_admissions. prediction = 0.3 * last_admissions + 0.7 * seasonal. Clip to >= 0. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the last observation is 150 (2024-04-27, April) while the target is 2024-11-16 (November flu season). The prior-year anchor 2023-11-18 has 373 admissions. The parent's 90/10 blend gives 0.9*150+0.1*373=172.3, heavily anchored on a stale April value that is in a completely different season. A 30/70 blend gives 0.3*150+0.7*373=306.1, much closer to the expected November magnitude.", "title": "Seasonal-dominant long-lag blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-03-23"], "expected": "Forecast is approximately 306 (0.3*150 + 0.7*373), which is > 200, confirming seasonal dominance over the stale April persistence value of 150."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 513.9342857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence-primary seasonal long lag (n011-d001).

Mechanism:
- Read task.json and history.csv. Sort by date, keep only rows with date <= target_end_date.
- If no rows remain, prediction = 0.0.
- Let last be the final row and lag = (target_end_date - last.date).days.
- If lag <= 28: prediction = last.admissions (persistence).
- If lag > 28:
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row to anchor within 14 days (tie-break: earlier date).
  3. If found, seasonal = that row's admissions; otherwise seasonal = last.admissions.
  4. prediction = 0.9 * last.admissions + 0.1 * seasonal.
- Clip prediction to >= 0.

This blends the current level (90% weight) with target-date-specific seasonality
(10% weight) for stale-history origins, anchoring on the most recent observation
while retaining enough target-specific seasonal variation to avoid repeated
fallback forecasts.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_admissions
        else:
            # Long lag: 90/10 blend of persistence and prior-year seasonality
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                seasonal = candidate["admissions"]
            else:
                # Fallback: no seasonal row found, use persistence for both
                seasonal = last_admissions

            prediction = 0.9 * last_admissions + 0.1 * seasonal

    # Clip to nonnegative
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
