# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n092. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d000", "hypothesis": "For the 28 short-lag origins (14-day gap), the last 4-6 observations often show a clear directional trend (uptick or decline in influenza season). Pure persistence ignores this momentum. A damped linear trend extrapolated one week forward will reduce MAE on short-lag origins by tracking the recent slope, especially during rapid seasonal ramps where the next week is systematically higher or lower than the last observed week.", "implementation_instructions": "1. Read task.json and history.csv as in parent. Filter to date <= min(issue_date, target_end_date), finite admissions, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag branch): take the last min(6, n) observations. If n < 3, fall back to persistence (pred = last_val). Otherwise, fit an OLS line y = a + b*x where x = 0,1,2,...,k-1 (k = number of points used) and y = the admissions values. Compute steps = round(lag_days / 7). Extrapolated = a + b*(k-1+steps). Damped increment = 0.7 * b * steps. pred = last_val + damped_increment. If b <= 0 (non-positive slope), use persistence (pred = last_val). Clamp pred to >= 0. 4. If lag_days > 120 (long-lag branch): keep parent logic unchanged (50/50 blend of seasonal anchor and last_val). 5. Fallback: if any computation yields non-finite or negative, use last_val clamped to 0. Write round(pred, 2) to prediction.json.", "rationale": "In the short_lag fixed input, the last six values are 287, 261, 548, 1070, 1440, 2516 — a steep uptrend where the last value (2516) is clearly below the trajectory. Persistence at 2516 would under-predict the target week (2024-11-23) if the seasonal ramp continues. The parent discards all trend information for short-lag origins, using only the single last observation.", "title": "Damped trend extrapolation for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction strictly greater than 2516 (last observed value) because the last 4+ values show a positive slope and the damped trend adds a positive increment to the persistence baseline."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6276.285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Blended seasonal-persistence for long-lag origins in weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120: use persistence (pred = last_val).
  6. If lag_days > 120: compute target_52w_ago = target_end_date - 364 days.
     Find the observation nearest to target_52w_ago within a 14-day window.
     If found, blend: pred = 0.5 * seasonal_anchor + 0.5 * last_val.
     If not found, fall back to persistence (pred = last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags (<= 120 days), the last observation is fresh and persistence
  is appropriate. For long lags (> 120 days), the last observation is from a
  different season (e.g., spring data predicting fall/winter). The prior-year
  seasonal anchor captures the seasonal level, but the last observation carries
  information about the current season's overall magnitude. Blending 50/50
  hedges between year-over-year level shifts and seasonal shape, which is
  expected to reduce absolute error on the 7 long-lag origins (gaps 161-203 days)
  when the current season's level differs from last year's.

Deviation from parent: The parent uses pure seasonal anchor for long lags,
discarding the last observation entirely. This implementation blends the
seasonal anchor with the last observation at 50/50, following planner
direction n021-d001.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        # Short lag: persistence
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
    else:
        # Long lag: blend seasonal anchor with last observation
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        seasonal_anchor = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if seasonal_anchor is not None and np.isfinite(seasonal_anchor):
            pred = 0.5 * seasonal_anchor + 0.5 * last_val
        else:
            # Fallback: no seasonal anchor found, use persistence
            pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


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
