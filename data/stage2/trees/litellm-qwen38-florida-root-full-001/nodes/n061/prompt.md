# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n061. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d001", "hypothesis": "When the latest observation is far from target_end_date, the appropriate level is the prior-year value at the target calendar week, not the current seasonal level scaled by a spring-to-winter ratio. Using that anchor should reduce MAE on the 7 long-lag origins, while a damped same-season adjustment can refine short-lag origins when recent same-season data exist.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, keep rows with date <= issue_date, and sort ascending. If empty, write 0.0. Set anchor_date = target_end_date - 364 days; choose A as the row closest to anchor_date within 21 days, earliest on a tie. If none, choose the row closest to anchor_date - 364 days within 21 days; if none, set A = median and has_anchor=False. Let last_date be the final row and lag_days = max(0, (target_end_date - last_date).days). Set adj=1.0. If has_anchor and lag_days <= 70: current_recent = median of the last up to 8 rows; prior_recent = median of rows within 7 days of the selected anchor row date; if prior_recent is finite and > 0, adj = cap(1 + 0.5 * (current_recent / prior_recent - 1), 0.6, 1.6); if prior_recent is zero or missing, keep adj=1.0. If lag_days <= 28: prediction = 0.5 * last_value + 0.5 * A * adj using only finite terms; if no finite term exists, prediction=0.0. Otherwise: prediction = A * adj if A is finite, else last_value if finite, else median, else 0.0. Replace nonfinite or negative values with 0.0 and write a finite nonnegative float.", "rationale": "In long_lag the latest observation is 2024-04-27=266, target_end_date is 2024-11-16, and the prior-year target-week row is 2023-11-18=652, whereas the parent's ratio denominator is 2023-04-29=137.", "title": "Calendar seasonal anchor with same-season adjustment gate", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "lag_days=203 disables the same-season adjustment; the anchor nearest target_end_date - 364 days is 2023-11-18=652, so the forecast is 652 and 2023-04-29=137 is not used as a denominator."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 929.8206926367429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Exponentially-weighted level with seasonal position ratio for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending.
2. If fewer than 10 rows, write median of admissions as prediction and exit.
3. Estimate current_level via exponential weighted average of all admissions with half-life = 28 days.
   Weight for observation i: w_i = 0.5^((last_date - date_i).days / 28).
   current_level = sum(w_i * admissions_i) / sum(w_i).
4. Estimate seasonal position ratio:
   a. target_analogue_date = target_end_date - 364 days. Find the history row closest to this date (within 21 days). Call its value target_seasonal.
   b. current_analogue_date = last_obs_date - 364 days. Find the history row closest to this date (within 21 days). Call its value current_seasonal.
   c. If both found and current_seasonal > 0: seasonal_ratio = target_seasonal / current_seasonal.
   d. If current_seasonal == 0 or not found: seasonal_ratio = 1.0.
   e. Cap seasonal_ratio at [0.2, 5.0] to prevent extreme values.
5. prediction = current_level * seasonal_ratio.
6. Fallback: if prediction is not finite or negative, use median of all admissions.
7. Write {"prediction": float(prediction)} to ./working/prediction.json.

Applicability: This approach captures both the current trajectory (via EWMA) and the expected seasonal shift
(via the ratio of target season level to current season level from prior years). Unlike the parent's damped
ratio approach which under-corrects in strong seasonal transitions (e.g., April-to-November), this method
directly scales the current level by the full seasonal ratio, providing better correction when the seasonal
position changes dramatically.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Step 1: Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Step 2: Fallback for insufficient history
    if n_rows < 10:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 3: Estimate current_level via EWMA with half-life = 28 days
    last_date = df["date"].iloc[-1]
    dates = df["date"].values
    admissions = df["admissions"].values.astype(float)

    # Compute weights: w_i = 0.5^((last_date - date_i).days / 28)
    time_diffs = (last_date - pd.Series(dates)).dt.days.values.astype(float)
    weights = 0.5 ** (time_diffs / 28.0)
    current_level = float(np.sum(weights * admissions) / np.sum(weights))

    # Step 4: Estimate seasonal position ratio
    # a. target_analogue_date = target_end_date - 364 days
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    target_diffs = (df["date"] - target_analogue_date).abs()
    target_idx = target_diffs.idxmin()
    target_diff_days = target_diffs[target_idx]

    if target_diff_days <= pd.Timedelta(days=21):
        target_seasonal = float(df.loc[target_idx, "admissions"])
    else:
        target_seasonal = None

    # b. current_analogue_date = last_obs_date - 364 days
    current_analogue_date = last_date - pd.Timedelta(days=364)
    current_diffs = (df["date"] - current_analogue_date).abs()
    current_idx = current_diffs.idxmin()
    current_diff_days = current_diffs[current_idx]

    if current_diff_days <= pd.Timedelta(days=21):
        current_seasonal = float(df.loc[current_idx, "admissions"])
    else:
        current_seasonal = None

    # c/d. Compute seasonal ratio
    if (
        target_seasonal is not None
        and current_seasonal is not None
        and current_seasonal > 0
    ):
        seasonal_ratio = target_seasonal / current_seasonal
    else:
        seasonal_ratio = 1.0

    # e. Cap seasonal_ratio
    seasonal_ratio = max(0.2, min(5.0, seasonal_ratio))

    # Step 5: prediction
    prediction = current_level * seasonal_ratio

    # Step 6: Fallback
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 7: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
