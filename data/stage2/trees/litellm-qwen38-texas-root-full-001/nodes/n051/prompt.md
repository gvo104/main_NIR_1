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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "When the latest observation is more than 21 days before target, prior-year ratios between target-period level and the stale observation's calendar period show when target is seasonally lower than spring; applying only ratios below 1 to the latest value should reduce early-fall overprediction and keep persistence when ratio is >=1.", "implementation_instructions": "Read task.json and history.csv, sort by date, keep rows with date <= issue_date. Let d0/v0 be the latest finite row. If none, write 0. If (target_end_date - d0).days <= 21, prediction=v0. If lag > 21: for offset in 1,2,3, set t=target_end_date-pd.DateOffset(years=offset) and s=d0-pd.DateOffset(years=offset). Find the nearest finite row to t within 14 days and the nearest finite row to s within 14 days. If both exist and the spring value is >0, add ratio=target_value/spring_value; skip zero or negative denominators. If ratios exist, r=median(ratios); if r < 1, prediction=max(0, v0*r), else prediction=v0. If no ratios exist, prediction=v0. If no v0 exists, prediction=0. Write finite nonnegative prediction.", "rationale": "In long_lag, latest 2024-04-27=150, prior spring 2023-04-29=110, and prior target 2023-11-18=373, so an uncapped seasonal anchor would rise far above the stale level, while the capped ratio returns to 150.", "title": "Long-lag downward-capped seasonal ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "lag=203; nearest prior-year ratio is 373/110 > 1, so the cap branch uses persistence and prediction=150."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 551.0428571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal median anchor for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, pool observations from multiple prior years at the same
  calendar period and use their median as the forecast.
  Specifically, for offset in [1, 2, 3], find all rows within 14 days of
  (target_end_date - offset years), pool all values, and take the median.
- Fallback: if pool is empty, use last valid observation. If no valid observation, use 0.

Rationale:
The parent's single prior-year anchor (nearest point to target-1yr) underperforms
pure persistence by ~78 points on average across the 7 long-lag origins, indicating
the single-year value is noisy. With 83+ rows spanning ~1.6 years, at least two prior
years of the same calendar period are available, providing a more stable seasonal
estimate via the multi-year median.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def _multi_year_median(df, target_end_date, fallback_val=None):
    """Pool observations from multiple prior years at the same calendar period
    and return their median. Falls back to fallback_val or 0 if pool is empty."""
    pool = []

    for offset in [1, 2, 3]:
        anchor_date = target_end_date - pd.DateOffset(years=offset)
        diffs = (df["date"] - anchor_date).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidates = df[mask]

        for _, row in candidates.iterrows():
            if pd.notna(row["admissions"]):
                pool.append(float(row["admissions"]))

    if len(pool) > 0:
        return max(0.0, float(np.median(pool)))

    # Fallback: last valid observation
    if fallback_val is not None and np.isfinite(fallback_val):
        return max(0.0, float(fallback_val))

    return 0.0


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        # No valid observation, go directly to multi-year median
        prediction = _multi_year_median(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            prediction = _multi_year_median(df, target_end_date, v0)

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
