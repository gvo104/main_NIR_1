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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "The parent crashes because numpy.timedelta64 scalars lack a .days attribute. Wrapping with pd.Timedelta() restores the .days property, preserving the intended seasonal-ratio method for both short-lag and long-lag branches. Expected effect: all 35 origins produce finite nonnegative predictions, recovering the MAE that the method would have achieved.", "implementation_instructions": "1. Read task.json and history.csv as in the parent; parse dates, sort, filter date <= issue_date.\n2. Replace every occurrence of int(series.values[idx].days) with int(pd.Timedelta(series.values[idx]).days). There are exactly three sites:\n   a) The S-computation: min_diff_days = int(pd.Timedelta(date_diffs.values[min_idx]).days)\n   b) The short-lag inner loop: diff_days = int(pd.Timedelta(diffs.values[idx]).days)\n   c) The long-lag inner loop: diff_days = int(pd.Timedelta(diffs.values[idx]).days)\n3. Keep all other logic identical: S fallback to median of last min(12,n); short-lag uses last min(4,n) rows with mean ratio R in [0.1,10]; long-lag uses last min(12,n) rows with median ratio R clipped to [0.25,4]; final clamp to finite nonnegative.\n4. Fallback: if n==0 write 0. If no observation within 14 days of prior-year target, S = median of last min(12,n) values. If fewer than 2 (short) or 4 (long) valid ratio pairs, prediction = S.", "rationale": "The traceback shows the exact failure at line 56: date_diffs.values[min_idx].days raises AttributeError because .values on a timedelta64 Series yields numpy.timedelta64 scalars, not Python datetime.timedelta objects. The same pattern appears in two inner loops (short-lag and long-lag ratio computation), so all three sites must be fixed.", "title": "Fix timedelta64 .days with pd.Timedelta wrapper", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Code runs without error; enters short-lag branch (lag_days=14<=42); S=534 (2023-11-25 is 2 days from 2023-11-23); prediction is a finite nonnegative number."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-a9921144f0a44e85b9ac06dbd6e05aeb.py", line 142, in <module>
    main()
  File "/workspace/.stage0-a9921144f0a44e85b9ac06dbd6e05aeb.py", line 56, in main
    min_diff_days = int(date_diffs.values[min_idx].days)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.timedelta64' object has no attribute 'days'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-e318ae72d05b48c9b71fc1e340028fa0.py", line 142, in <module>
    main()
  File "/workspace/.stage0-e318ae72d05b48c9b71fc1e340028fa0.py", line 56, in main
    min_diff_days = int(date_diffs.values[min_idx].days)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.timedelta64' object has no attribute 'days'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-28de868b49854f11ab9cf64184e5d714.py", line 142, in <module>
    main()
  File "/workspace/.stage0-28de868b49854f11ab9cf64184e5d714.py", line 56, in main
    min_diff_days = int(date_diffs.values[min_idx].days)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.timedelta64' object has no attribute 'days'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Long-lag season-scale seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv; parse dates, sort, keep date <= issue_date.
2. If n=0, write 0.
3. Compute S: observation closest to (target_end_date - 365 days) within 14 days;
   tie-break earlier date (naturally handled by sorted order + argmin).
   If none within 14 days, S = median of last min(12, n) values.
4. Short-lag (lag_days <= 42): parent logic preserved exactly - last min(4,n) rows,
   mean current / mean matched prior-year values; if >= 2 pairs and R in [0.1,10],
   prediction = S*R, else S.
5. Long-lag (lag_days > 42): take last min(12,n) rows; for each (d,v), find closest
   d-365 within 14 days; if p>0 add r=v/p. If >= 4 valid ratios, R = median(r)
   clipped to [0.25, 4], prediction = S*R; otherwise prediction = S.
6. Clamp to finite nonnegative.

Improvement over parent: The parent uses plain seasonal naive (S) for all long-lag
cases, discarding the latest spring level. This version scales S by a clipped median
ratio from the last 12 available weeks to their prior-year equivalents, capturing
persistent season-intensity shifts expected to reduce long-lag MAE.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute S: observation closest to (target_end_date - 365 days)
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        min_idx = int(np.argmin(date_diffs.values))
        min_diff_days = int(date_diffs.values[min_idx].days)

        if min_diff_days <= 14:
            S = float(df["admissions"].iloc[min_idx])
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            S = float(df["admissions"].iloc[-k:].median())

        # Compute lag_days
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 42:
            # Short-lag branch: parent logic preserved
            k = min(4, n)
            recent = df.iloc[-k:]

            current_values = []
            prior_year_values = []

            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])
                current_values.append(obs_value)

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    prior_year_values.append(float(df["admissions"].iloc[idx]))

            if len(prior_year_values) >= 2:
                mean_current = sum(current_values) / len(current_values)
                mean_prior = sum(prior_year_values) / len(prior_year_values)

                if mean_prior > 0:
                    R = mean_current / mean_prior
                    if math.isfinite(R) and 0.1 <= R <= 10.0:
                        prediction = S * R
                    else:
                        prediction = S
                else:
                    prediction = S
            else:
                prediction = S
        else:
            # Long-lag branch: season-scale
            k = min(12, n)
            recent = df.iloc[-k:]

            ratios = []
            for i in range(len(recent)):
                obs_date = recent["date"].iloc[i]
                obs_value = float(recent["admissions"].iloc[i])

                py_date = obs_date - pd.Timedelta(days=365)
                diffs = (df["date"] - py_date).abs()
                idx = int(np.argmin(diffs.values))
                diff_days = int(diffs.values[idx].days)

                if diff_days <= 14:
                    p_val = float(df["admissions"].iloc[idx])
                    if p_val > 0:
                        ratios.append(obs_value / p_val)

            if len(ratios) >= 4:
                R = float(np.median(ratios))
                R = max(0.25, min(4.0, R))
                prediction = S * R
            else:
                prediction = S

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
