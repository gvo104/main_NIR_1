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
{"direction_id": "n021-d001", "hypothesis": "The ratio approach assumes last year's seasonal shape is preserved and only the amplitude changes. Holt-Winters with weekly seasonality (period=52) learns the full seasonal profile, level, and trend from all available history, capturing interannual shape shifts that a single-point ratio cannot. Expected to improve on the ratio when the seasonal shape or peak timing shifts year-over-year.", "implementation_instructions": "Read task.json and history.csv. Parse dates, sort by date. If n >= 104: use statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'. Fit on the admissions series (index by week number from first date). Forecast to the week index corresponding to target_end_date (weeks from first date = (target_end_date - first_date).days // 7). prediction = max(0, forecast value). If n < 104 (insufficient for 2 full seasons): fall back to single-week seasonal ratio (same as Direction 1: S_target * (last_value / S_recent), with S_recent==0 fallback to S_target). Fallbacks: empty history → 0; if ExponentialSmoothing raises an exception, fall back to single-week ratio. Clamp to >= 0. Write to ./working/prediction.json.", "rationale": "The parent discards all seasonal information except one reference point from last year. The history contains 111 rows (~2.1 years) for short_lag, providing enough data to estimate a full 52-week seasonal pattern plus trend, which the ratio approach cannot exploit.", "title": "Holt-Winters exponential smoothing", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-10-05"], "expected": "Holt-Winters path taken (n=111 >= 104); forecast is a finite nonnegative number"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 384.3658021036155. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Two-week average ratio (year-over-year intensity scaling) for weekly NY flu admissions.

Mechanism:
- For short-lag origins (weeks_ahead <= 4): Scale last year's target-week value
  by the ratio of this year's recent 2-week average to last year's same-week value.
  Using the 2-week average in the numerator reduces variance from single-week spikes
  while preserving the overall intensity signal.
  prediction = S_target * (recent_level / S_recent)
  where recent_level = mean of the last min(2, n) admissions values
        S_target     = admissions of row closest to (target_end_date - 364 days)
        S_recent     = admissions of row closest to (last_date - 364 days)

- For long-lag origins (weeks_ahead > 4): Use pure seasonal naive — the
  observation closest to target_end_date - 364 days.

Fallbacks:
- Empty history: prediction = 0.
- n == 1: recent_level = that single value.
- S_recent == 0 or missing: fall back to pure seasonal naive (S_target).
- Prediction clamped to >= 0.

Applicability: Most useful when the current flu season is ramping and its
intensity differs from last year. The 2-week average ratio approach stabilizes
predictions against single-week noise (e.g., 0→5→7→15→55 early season ramp)
while still capturing interannual intensity change.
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
            # Short-lag: seasonal ratio with 2-week average numerator
            # a) recent_level: mean of last min(2, n) admissions
            k = min(2, n)
            recent_level = float(df["admissions"].iloc[-k:].mean())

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
