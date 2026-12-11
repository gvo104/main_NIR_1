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

sample_id: n062. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d000", "hypothesis": "The last single observation is susceptible to weekly noise (e.g., the dip from 130 to 89 in the short_lag recent rows). Replacing L with the median of the last 3 observations yields a more stable level estimate, reducing MAE on short-lag origins (28 of 35) where a single anomalous week would otherwise pull the 0.75-weighted level term off the true trajectory.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28 (short-lag branch): set L_robust = median of the last min(3, n) admissions values (use np.median on the tail of the admissions column). 4. Compute P and S exactly as in the parent (find_nearest_obs with max_days=7). 5. If P missing: prediction = L_robust. 6. If S missing or S <= 0: prediction = 0.75*L_robust + 0.25*P. 7. Otherwise: r = L_robust/S clipped to [0.25, 4.0]; r_s = 1 + 0.25*(r-1); seasonal = P * r_s; prediction = 0.75*L_robust + 0.25*seasonal. 8. Long-lag branch (>28 days): unchanged from parent (seasonal naive with median fallback). 9. Fallback: empty history → 0. Clamp prediction to >= 0 and finite. Required inputs: history.csv, task.json. No new external data needed.", "rationale": "In the short_lag fixed input, the last six values are 30, 30, 70, 130, 89, 142. The week 2024-11-02 (89) is a clear dip relative to its neighbours (130, 142). The parent uses L=142 directly; a 3-week median (130, 89, 142 → 130) would be less sensitive to a single-week spike or dip, giving a more representative current-season level for the 0.75-weighted term.", "title": "Short-lag robust level via 3-week median", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "L_robust = median(130, 89, 142) = 130; prediction uses 0.75*130 + 0.25*seasonal where seasonal is computed with r = 130/231 clipped, r_s = 1+0.25*(130/231-1); final prediction is between 190 and 210."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 468.77106316344816. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag shrunken seasonal-ratio blend for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  - L = last observed admissions
  - P = admissions closest to (target_end_date - 364 days) within 7 days
  - S = admissions closest to (last_date - 364 days) within 7 days
  - If P missing: prediction = L (persistence fallback)
  - If S missing or S <= 0: prediction = 0.75*L + 0.25*P
  - Else: r = L/S clipped to [0.25, 4.0], r_s = 1 + 0.25*(r-1),
    seasonal = P * r_s, prediction = 0.75*L + 0.25*seasonal
- For long-lag origins (>28 days): seasonal naive (prior year same week),
  fallback to median.
- Fallback: empty history -> 0.

Applicability: The shrunken ratio captures current-season strength relative to
prior year while limiting variance from full ratio scaling. Expected to be
strongest in late-fall weeks where both calendar anchors (P and S) exist.

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Ties choose the earlier date. Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None, False
    mask = date_diffs == min_diff
    candidates = df[mask].sort_values("date")
    return float(candidates["admissions"].iloc[0]), True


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
            # Short-lag: shrunken seasonal-ratio blend
            L = last_value

            # P: closest to target_end_date - 364 days within 7 days
            prior_target = target_end_date - pd.Timedelta(days=364)
            P, found_P = find_nearest_obs(df, prior_target, max_days=7)

            # S: closest to last_date - 364 days within 7 days
            prior_last = last_date - pd.Timedelta(days=364)
            S, found_S = find_nearest_obs(df, prior_last, max_days=7)

            if not found_P or P is None:
                prediction = L
            elif not found_S or S is None or S <= 0:
                prediction = 0.75 * L + 0.25 * P
            else:
                r = L / S
                r = max(0.25, min(4.0, r))
                r_s = 1.0 + 0.25 * (r - 1.0)
                seasonal = P * r_s
                prediction = 0.75 * L + 0.25 * seasonal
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
