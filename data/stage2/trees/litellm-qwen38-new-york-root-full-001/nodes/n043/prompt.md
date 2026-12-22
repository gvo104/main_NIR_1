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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "Using single-week values for the YoY ratio numerator and denominator introduces variance, especially near season onset when weekly counts are low and volatile. Replacing both with 2-week means (mean of last 2 observations / mean of last year's 2 corresponding observations) stabilizes the ratio estimate and should reduce MAE on the 28 short-lag origins where the ratio is most influential.", "implementation_instructions": "Read task.json and history.csv as before. For short-lag (weeks_ahead <= 4): (1) Compute S_target as before (row closest to target_end_date - 364d). (2) For the numerator, take the mean of the last 2 admissions (or last 1 if n<2). (3) For the denominator, find the two rows in history closest to (last_date - 364d) and (second_last_date - 364d), take their mean. (4) prediction = S_target * (numerator / denominator). Fallback: if either mean is 0 or undefined, fall back to pure seasonal naive (S_target). For long-lag (weeks_ahead > 4), use pure seasonal naive (S_target) as in direction 1. Clamp to >= 0. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the last two observations are 15 and 55 (mean=35), while last year's corresponding weeks include 88 (2023-11-11). The single-week ratio 55/88=0.625 is sensitive to the 55 being a spike or the start of a real ramp. A 2-week mean smooths this. The parent discards the second-most-recent observation (15) entirely; using it provides a more robust intensity estimate.", "title": "Smoothed 2-week YoY ratio for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction uses numerator mean(15,55)=35 and a denominator that includes 88 (from 2023-11-11, the row closest to 2024-11-09 minus 364d), yielding a ratio different from the parent's 55/88=0.625; specifically the ratio should be 35/mean(S_a, 88) where S_a is the row closest to 2024-11-02 minus 364d."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 347.101133593362. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped YoY ratio for long-lag origins — weekly NY flu admissions forecasting.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by the full ratio of this year's latest observation to last year's same-week value.
  prediction = S_target * (last_admissions / S_recent)
  where S_target = admissions of row closest to (target_end_date - 364 days)
        S_recent  = admissions of row closest to (last_date - 364 days)
        last_admissions = admissions of the most recent observation.

- For long-lag origins (weeks_ahead > 4): Use a damped (square-root) YoY ratio
  to partially capture interannual intensity change without over-extrapolating
  the phase difference between the recent peak and the target week.
  prediction = S_target * (last_admissions / S_recent)**0.5
  where S_target and S_recent are defined as above.

  Rationale: When the current season is much more intense than last year
  (e.g., peak 411 vs ~37 at same phase), pure seasonal naive under-predicts.
  The full ratio would over-correct because the recent observation is near
  peak while the target is in the declining/low phase. The square root dampens
  the correction, capturing part of the intensity shift.

Fallbacks:
- Empty history: prediction = 0.
- S_recent == 0 or missing: fall back to pure seasonal naive (S_target).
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

        # S_recent: admissions of row closest to last_date - 364 days
        recent_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - recent_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        S_recent = float(df["admissions"].iloc[idx_recent])

        if weeks_ahead > 4:
            # Long-lag: damped YoY ratio (square root)
            if S_recent > 0:
                ratio = last_admissions / S_recent
                prediction = S_target * (ratio**0.5)
            else:
                # Fallback: pure seasonal naive
                prediction = S_target
        else:
            # Short-lag: full YoY ratio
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
