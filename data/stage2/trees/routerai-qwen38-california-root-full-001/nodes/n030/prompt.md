# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "For short-lag origins, the latest value captures current level but ignores prior-year seasonal scale. The ratio of the latest value to the prior-year same-week value estimates current-season strength; applying a quarter-sized shrinkage to that ratio and using only a quarter weight on the adjusted prior-year target should reduce MAE when persistence is biased by seasonal ramp, while limiting variance relative to full ratio scaling. Expected effect is strongest in late-fall weeks where both anchors exist.", "implementation_instructions": "Modify only the parent short-lag branch (lag_days <= 28). Read task.json and history.csv as in the parent. Let L be the last observed admissions. If history is empty, write 0. Compute P as the admissions value of the history row closest to target_end_date - 364 days within 7 calendar days; if ties choose the earlier date. Compute S as the admissions value of the history row closest to last_date - 364 days within 7 days; if ties choose the earlier date. If P is missing, prediction = L. Else if S is missing or S <= 0, prediction = 0.75*L + 0.25*P. Else r = L / S, clip r to [0.25, 4.0], r_s = 1 + 0.25*(r - 1), seasonal = P * r_s, and prediction = 0.75*L + 0.25*seasonal. For lag_days > 28 keep the parent long-lag branch unchanged. Clip to finite nonnegative. Fallbacks: empty history 0; missing P persistence; zero denominator S <= 0 sets r_s=1 and uses the P blend; nonfinite outputs 0.", "rationale": "In short_lag, the last row 2024-11-09 has 142 admissions, the prior same-week row 2023-11-11 has 231, and the prior-year target row 2023-11-25 has 459; the parent short-lag persistence uses only 142 and discards both calendar anchors.", "title": "Short-lag shrunken seasonal-ratio blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "lag_days=14, r=142/231=0.6147, r_s=0.9037, seasonal=459*0.9037=414.8, prediction=0.75*142+0.25*414.8=210.2, not the parent 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Persistence short-lag, seasonal naive long-lag for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use persistence - the last observed admissions value as the forecast.
  This removes the noise from the parent's ratio scaling mechanism, which
  was too noisy for weekly flu admissions with high week-to-week variance.
- For long-lag origins (>28 days): use the nearest prior-year same-week
  observation (within 7 days); if unavailable, use the overall median.
- Fallback: if history is empty, prediction = 0.

Applicability: Best when the last observation is close to the target date
(persistence captures recent level) or when a clear seasonal pattern exists
(prior-year same-week captures annual recurrence).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence
            prediction = last_value
        else:
            # Long-lag: seasonal naive (prior year same week)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
