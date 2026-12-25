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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "Averaging last year's admissions within a ±7-day window around the target's year-ago date (instead of using a single closest point) provides a more robust seasonal baseline, reducing sensitivity to single-week anomalies in the 7 long-lag origins.", "implementation_instructions": "For long-lag origins (weeks_ahead > 4): (1) Compute target_last_year = target_end_date - 364 days. (2) Find all history rows with dates within ±7 days of target_last_year. (3) If at least one such row exists, prediction = mean of their admissions. (4) If none within ±7 days but at least one within ±21 days, use the single closest (parent behavior). (5) If no row within 21 days, use median of all admissions. For short-lag origins, retain parent logic unchanged. Clamp to >= 0.", "rationale": "In the long_lag case, the single closest point to 2023-11-18 gives 123, but 2023-11-11 (5 days earlier) has value 88. A single point can be an outlier relative to the local seasonal level. The ±7-day window captures the local trend around the target week.", "title": "Windowed seasonal naive for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "target_last_year = 2023-11-18. Window ±7 days includes 2023-11-11 (value 88) and 2023-11-18 (value 123). Prediction = mean(88, 123) = 105.5, which differs from the parent's single-point prediction of 123."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Pure seasonal naive for long-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Retain the parent's full YoY ratio
  logic. Scale last year's target-week value by the ratio of this year's latest
  observation to last year's same-week value.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions of row closest to (target_end_date - 364 days)
        S_recent  = admissions of row closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive (S_target)
  without any ratio computation.
  prediction = S_target
  where S_target = admissions of row closest to (target_end_date - 364 days).

  Rationale: The damped YoY ratio for long-lag origins compares a peak-phase
  observation (e.g., 163 in late April) to an onset-phase observation from a
  year earlier (e.g., 37 in late April prior year), producing a spurious
  intensity ratio (~4.4) that over-scales the seasonal naive baseline.
  Reverting to pure seasonal naive removes this phase mismatch.

Fallbacks:
- Empty history: prediction = 0.
- Long-lag: if no row is within 21 days of target_end_date - 364, use the
  median of all admissions in the history.
- Short-lag: if S_recent == 0 or missing, fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Applicability: Most useful when the current flu season intensity differs
significantly from last year and the forecast origin is far from the target
(long lag means we're forecasting well past the last available observation).
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])
        min_diff_target = diffs_target.iloc[idx_target]

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            if min_diff_target <= pd.Timedelta(days=21):
                prediction = S_target
            else:
                # Fallback: median of all admissions
                prediction = float(df["admissions"].median())
        else:
            # Short-lag: full YoY ratio
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            if S_recent > 0:
                prediction = S_target * (last_admissions / S_recent)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target

    # Clamp to nonnegative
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
