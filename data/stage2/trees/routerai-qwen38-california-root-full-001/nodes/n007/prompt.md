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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "Weekly influenza admissions during the rising phase exhibit positive momentum; a linear trend fitted to the last 6 weeks extrapolated to the target date captures this acceleration that pure persistence ignores. Blending 50/50 with persistence dampens overshoot when the trend reverses. Expected effect: for short-lag origins in the rising phase, the prediction exceeds persistence and tracks the true upward trajectory; for flat or declining phases, the blend stays close to persistence, limiting downside risk.", "implementation_instructions": "1. Read task.json and history.csv as before. Compute lag_days. 2. If lag_days <= 28 (short lag): a) Take the last min(6, n) observations. b) If n >= 3: assign x = 0, 7, 14, ... (weeks from the first of the window) and y = admissions values. Fit OLS line y = a + b*x using numpy.polyfit(x, y, 1). Compute x_target = (target_end_date - first_date_in_window).days. trend_pred = a + b * x_target. Clamp trend_pred to >= 0. c) persistence = last_value. d) If b > 0 (upward trend): prediction = 0.5 * trend_pred + 0.5 * persistence. If b <= 0: prediction = persistence (do not extrapolate downward trends aggressively). e) If n < 3: prediction = persistence. 3. If lag_days > 28 (long lag): same as parent (prior-year same-week within 7 days, else median). 4. Clamp to [0, inf]. If no observations, output 0. Fallback: if numpy.polyfit fails or produces non-finite values, use persistence.", "rationale": "In the short_lag case, the last six values (30, 30, 70, 130, 89, 142) show a clear upward trend with a positive linear slope of approximately 3.25 admissions/week. Extrapolating 2 weeks forward gives ~184, well above the persistence value of 142. The parent's pure persistence discards this momentum signal entirely.", "title": "Linear trend extrapolation blended with persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"], "expected": "With last 6 values (30,30,70,130,89,142) the slope is positive (~3.25/wk), so the upward-trend branch is taken. Prediction = 0.5*~184 + 0.5*142 ≈ 163, which is strictly greater than persistence (142), confirming the trend branch activated."}}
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
