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

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "Weekly flu admissions have high week-to-week variance. The last single observation may be an upward or downward spike relative to the underlying level. Averaging the last two observations reduces the variance of the forecast estimator. Expected effect: modest MAE reduction on the 28 short-lag origins by smoothing single-week noise, while still tracking recent level closely (2-week window is short enough to follow trends).", "implementation_instructions": "Modify the short-lag branch (<=28 day gap): (1) If history has at least 2 rows, prediction = mean of the last two admissions values. (2) Fallback if only 1 row: prediction = that single value (reduces to persistence). (3) Fallback if 0 rows: prediction = 0. Keep the long-lag branch unchanged from the parent (multi-year seasonal median). Clip to nonnegative finite.", "rationale": "In the short_lag case, the last two values are 89 and 142 (a 53-unit swing in one week). Pure persistence outputs 142, which may overstate the level if 142 is a spike. The 2-week average (115.5) is a more stable estimate of the current level. The parent discards the second-most-recent observation entirely, which carries information about the current level.", "title": "Two-week average for short-lag persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "The short-lag branch activates (gap 14 days <= 28). Last two observations are 2024-11-09 (142) and 2024-11-02 (89). Prediction = (142 + 89) / 2 = 115.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 544.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag multi-year same-week seasonal median for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use persistence - the last observed admissions value as the forecast.
- For long-lag origins (>28 days): build a candidate set by iterating k=1,2,...
  computing candidate_date = target_end_date - 364*k, and for each candidate date
  finding the nearest history row within 7 days (earlier date wins ties). Include
  the admissions value if found. Stop when candidate_date is earlier than the
  first history date. Prediction = median of all candidate admissions (average of
  two middle values for even count).
  If candidate set is empty, fall back to nearest prior-year target within 7 days;
  if that is missing, use median of all admissions; if history is empty, 0.
- Clip to finite nonnegative.

Applicability: Best when the last observation is close to the target date
(persistence captures recent level) or when multiple prior-year same-week
observations are available (median provides a more stable seasonal level than
a single year's value, reducing sensitivity to atypical peaks).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple. Uses earlier date for ties (df is sorted ascending).
    """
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
            # Long-lag: multi-year same-week seasonal median
            first_date = df["date"].iloc[0]
            candidates = []
            k = 1
            while True:
                candidate_date = target_end_date - pd.Timedelta(days=364 * k)
                if candidate_date < first_date:
                    break
                val, found = find_nearest_obs(df, candidate_date, max_days=7)
                if found and val is not None:
                    candidates.append(val)
                k += 1

            if candidates:
                prediction = float(np.median(candidates))
            else:
                # Fallback: nearest prior-year target within 7 days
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
