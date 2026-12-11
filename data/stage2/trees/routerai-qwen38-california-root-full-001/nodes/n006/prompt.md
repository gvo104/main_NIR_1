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

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "The current season's intensity relative to the prior year at the same calendar position is a stable ratio that can scale the prior-year target-week value to predict the current target. Expected effect: for short-lag origins where the season is building, this produces a prediction higher than pure persistence (which ignores the seasonal shape), reducing MAE when the target week is in the rising or peak phase. When the ratio is near 1, it converges to the prior-year value; when the season is weaker, it scales down appropriately.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28 (short lag): a) Compute prior_year_ref = last_obs_date - 364 days. Find the observation in history closest to prior_year_ref (within 14 days). Call its value 'ref_prior'. b) Compute prior_year_target = target_end_date - 364 days. Find the observation in history closest to prior_year_target (within 14 days). Call its value 'target_prior'. c) If both found and ref_prior > 0: ratio = last_value / ref_prior; prediction = target_prior * ratio. d) If ref_prior is 0 or not found, or target_prior not found: fall back to persistence (last_value). 4. If lag_days > 28 (long lag): a) Find observation closest to (target_end_date - 364 days) within 7 days. If found, use its value. b) Otherwise use median of all observations. 5. Clamp to [0, inf]. If no observations, output 0. Fallback for zero denominators: if ref_prior == 0, use persistence.", "rationale": "In the short_lag case, the last observation (2024-11-09, value 142) is only 61% of the prior-year same-position value (2023-11-11, value 231), yet the prior-year target-week value (2023-11-25) is 459. Pure persistence outputs 142, discarding the seasonal shape information that suggests the target week should be substantially higher than the last observed week if the season follows a similar trajectory.", "title": "Seasonal ratio scaling for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Prediction equals 459 * (142/231) ≈ 282, which is strictly greater than the persistence value 142 and less than the prior-year target 459, confirming the seasonal ratio branch was taken."}}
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
Latest observation persistence for weekly CA influenza hospital admissions.

Mechanism:
- If the gap between the last observed date and target_end_date is <= 28 days,
  output the last observed admissions value (persistence).
- If no observations exist, output 0.
- If the gap > 28 days, fall back to the nearest prior-year same-week observation
  (target_end_date - 364 days) within 7 days; if none found, use overall median.

Applicability: Best when recent data is available (short lag). For long lags,
uses seasonal prior-year evidence.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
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
        last_value = df["admissions"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            prediction = float(last_value)
        else:
            # Fallback: nearest prior-year same-week within 7 days
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_year_target).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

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
