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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "The multi-year median for long-lag aggregates a small number of prior-year same-week values (often only 1-2) and is sensitive to atypical peaks or troughs in any single year. A single nearest prior-year value (seasonal naive) avoids this aggregation bias. Expected effect: reduces long-lag MAE by removing the median's sensitivity to outlier years, recovering the n014-level performance (516 vs 544). Applies to the 7 long-lag origins (161-203 day gap).", "implementation_instructions": "Replace the long-lag branch (>28 day gap) as follows: (1) Compute prior_year_target = target_end_date - 364 days. (2) Find the nearest observation in history within 7 days of prior_year_target (earlier date wins ties). (3) If found, prediction = that observation's admissions value. (4) Fallback if not found: use the median of all admissions in history. (5) Fallback if history is empty: prediction = 0. Keep the short-lag branch (<=28 days) unchanged as persistence (last observed value). Clip to nonnegative finite.", "rationale": "The parent (n031, MAE 544.03) regressed from n014 (MAE 516.03) solely due to the long-lag mechanism change from seasonal naive to multi-year median. Since both use identical persistence for the 28 short-lag origins, the 28-point MAE increase is entirely attributable to the 7 long-lag origins, indicating the median is worse in this regime.", "title": "Revert long-lag to seasonal naive (single nearest prior-year)", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "The long-lag branch activates (gap 203 days > 28). prior_year_target = 2024-11-16 - 364d = 2023-11-18. Nearest observation within 7 days is 2023-11-18 with value 360. Prediction equals 360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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
