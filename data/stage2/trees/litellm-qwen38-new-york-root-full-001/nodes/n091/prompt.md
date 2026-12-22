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
{"direction_id": "n044-d001", "hypothesis": "For long-lag origins, the target is 23-29 weeks beyond the last released observation, so calendar seasonality is the strongest available signal. The parent uses only the most recent prior-year target week, which is high-variance; recency-weighted averaging of all available prior-season target-week values should reduce variance and MAE on the seven long-lag origins, with fallback to the single prior value when only one anchor exists.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, filter date <= issue_date, sort by date. If empty, write 0. Let last_date be the final row and weeks_ahead=(target_end_date-last_date).days/7. If weeks_ahead<=4, use the parent short-lag single-week ratio: S_target=closest to target_end_date-Timedelta(days=364), S_recent=closest to last_date-Timedelta(days=364); if S_recent<=0 pred=S_target else pred=S_target*recent_level/S_recent; clamp. If weeks_ahead>4, collect anchors for k=1,2,3: anchor_date=target_end_date-pd.DateOffset(years=k), find the closest history date, and accept it if abs difference <=14d. If no anchors, pred=mean admissions (0 if all zero). If one anchor, pred=that value. If multiple anchors, assign weights 2,1,1 in k order, normalize, and pred=sum(weight*value)/sum(weight). Replace nonfinite values with 0, clamp >=0, and write finite JSON.", "rationale": "long_lag has target_lag_days=203, history_rows=83, last observation 2024-04-27=163, and supplied prior winter 2023-11-18=123, indicating that multiple same-week seasons are available in the history but the parent uses only one.", "title": "Recency-weighted multi-season long-lag anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "weeks_ahead=29 takes the long branch; 2023-11-18 (123) is selected as the k=1 prior-season target-week anchor, while 2024-04-27 is only used to determine the branch."}}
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
Single-week seasonal ratio (year-over-year intensity scaling) for weekly NY flu admissions.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by the ratio of this year's single most recent week to last year's same-week value.
  Using the single most recent week (rather than a 2-week average) in the numerator
  captures the current intensity level more accurately during early-season ramps,
  where the 2-week average dampens the signal.
  prediction = S_target * (recent_level / S_recent)
  where recent_level = float(df['admissions'].iloc[-1])  (single most recent week)
        S_target     = admissions of row closest to (target_end_date - 364 days)
        S_recent     = admissions of row closest to (last_date - 364 days)

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive — the
  observation closest to target_end_date - 364 days.

Fallbacks:
- Empty history: prediction = 0.
- n == 0: prediction = 0.
- S_recent == 0: fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Deviation from parent (n021): The parent used a 2-week average in the numerator,
which regressed MAE from 334.04 (n009, single-week) to 384.37. This implementation
reverts to the single most recent week to recover that performance.

Applicability: Most useful when the current flu season is ramping and its
intensity differs from last year. The single-week ratio captures the current
intensity level without damping from averaging.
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
        weeks_ahead = (target_end_date - last_date).days / 7.0

        if weeks_ahead > 4:
            # Long-lag: seasonal naive — closest observation to same week last year
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(df["admissions"].iloc[idx])
        else:
            # Short-lag: seasonal ratio with single most recent week numerator
            # a) recent_level: single most recent week
            recent_level = float(df["admissions"].iloc[-1])

            # b) S_target: admissions of row closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_target = (df["date"] - target_last_year).abs()
            idx_target = diffs_target.idxmin()
            S_target = float(df["admissions"].iloc[idx_target])

            # c) S_recent: admissions of row closest to last_date - 364 days
            recent_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - recent_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            S_recent = float(df["admissions"].iloc[idx_recent])

            # d) Apply ratio scaling
            if S_recent > 0:
                prediction = S_target * (recent_level / S_recent)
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
