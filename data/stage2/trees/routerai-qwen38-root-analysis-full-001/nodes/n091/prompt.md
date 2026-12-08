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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "The parent's 2-point momentum (last + 0.5*(last-prev)) is sensitive to single-week noise and uses a fixed damping that does not account for the actual 2-week forecast horizon. A linear regression on the last 4-6 observations extrapolated to the target date with per-step damping provides a more robust trend estimate, reducing variance from noisy individual weeks while preserving directional signal during seasonal transitions.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates and admissions. Filter to date <= min(issue_date, target_end_date), finite values, sort by date. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 120 (short-lag): (a) Take the last min(6, n) observations. (b) Assign x = 0, 1, 2, ... to these observations (weekly index). (c) Fit OLS linear regression y = a + b*x using numpy.polyfit or manual least squares. (d) Compute x_target = (target_end_date - date_of_first_selected_obs).days / 7. (e) pred = a + b * x_target. (f) Apply damping: if b > 0, multiply b by 0.8 (dampen upward extrapolation); if b < 0, multiply b by 0.9 (dampen downward less aggressively since admissions floor at 0). Recompute pred = a + b_damped * x_target. (g) Fallback: if n < 3, use parent's momentum (last + 0.5*(last-prev) or last if n==1). 4. If lag_days > 120: use parent's seasonal-naive (nearest to target-364d within 14 days, else last_val). 5. Clamp to >= 0, ensure finite, write round(pred, 2).", "rationale": "In the short_lag case, the last 6 values (287, 261, 548, 1070, 1440, 2516) show a clear upward trend but with irregular step sizes (-26, +287, +522, +370, +1076). A 2-point momentum uses only the last noisy step (+1076), while a 6-point regression averages the trend, giving a more stable slope for the 2-week extrapolation.", "title": "Multi-week linear trend with horizon-aware damping", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "With n>=3, enters the regression branch. The 6-point slope is positive (upward trend), x_target ≈ 2.0 (two weeks after last obs), and the damped prediction is positive and finite, differing from the parent's 2-point momentum value of 3054."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5460.042857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped momentum for short-lag origins with seasonal fallback for long-lag origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120: use damped one-step trend pred = last + 0.5*(last - prev)
     (or just last if n == 1).
  6. If lag_days > 120: use seasonal-naive (nearest observation to target_end_date - 364d
     within 14-day window; fallback to last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags (<= 120 days), the last observation is fresh. A damped one-step
  trend captures the direction of seasonal change (rising in autumn, falling in spring)
  that pure persistence ignores. The 0.5 damping factor prevents over-extrapolation.
  For long lags (> 120 days), the last observation is from a different season, so a
  calendar-seasonal anchor (prior year same date) is more appropriate.

Deviation from parent: The parent uses pure persistence for short lags. This adds
a damped momentum term that should reduce MAE during periods of strong seasonal
change (rapid autumn build-up or spring decline).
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
        if n >= 2:
            prev_val = float(values[-2])
            pred = last_val + 0.5 * (last_val - prev_val)
        else:
            pred = last_val
    else:
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if tp is not None:
            pred = tp
        else:
            pred = last_val

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, last_val) if np.isfinite(last_val) else 0.0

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
