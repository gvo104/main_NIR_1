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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "For the 28 origins with a 14-day lag, the latest observation is one week before target. The historical step needed is last year's value at the latest observation's own calendar week to last year's target week, not a four-week step from d0-28 to d0. Aligning the seasonal ratio to the actual latest observation should reduce scaling bias and improve MAE on short-lag weeks by using the correct one-week seasonal increment.", "implementation_instructions": "Read task.json and history.csv, filter rows to date <= issue_date, and sort by date. Compute lag_days = target_end_date - last_observed_date. Keep the parent behavior for lag_days > 100. For lag_days <= 100: set d0 = target_end_date - 364 days, base = find_value_at_date(d0, 14 days), recent = last observed admissions, and aligned_denom_date = last_observed_date - 364 days, which is d0 - 14 for the 14-day validation origins. Set denom = find_value_at_date(aligned_denom_date, 14 days). If base is missing, prediction = mean of the last 3 admissions, or 0 if none. If denom is missing, denom <= 0, or base/denom is nonfinite, prediction = base if base is available, otherwise mean of the last 3 admissions. Otherwise ratio = base / denom, clip ratio to [0.25, 4.0], and prediction = recent * clipped_ratio. Ensure the final prediction is finite and nonnegative, writing the required JSON. Runtime is trivial and deterministic.", "rationale": "The short_lag case has latest 2024-11-09=182, target 2024-11-23, and calendar rows 2023-11-11=427 and 2023-11-25=534. The parent's denominator d0-28 skips the last year's week corresponding to the actual latest observation, so the supplied data contain the aligned denominator needed for a one-week seasonal step.", "title": "Aligned one-week seasonal ratio for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "short_lag enters the lag<=100 branch, uses recent 2024-11-09=182, base 2023-11-25=534, and aligned denominator 2023-11-11=427, returning 182*(534/427) approx 227.61, a finite nonnegative value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 375.5908760112279. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Lag-aware direct analogue for long-lag origins in weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Filter rows to date <= issue_date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 100 (long-lag regime, e.g., spring data for a fall target):
   - Compute d0 = target_end_date - 364 days (52-week analogue date).
   - Find val_d0 (exact or nearest within 14 days).
   - If found, prediction = val_d0 (direct seasonal analogue).
   - Fallback: mean of last 3 observations.
4. If lag_days <= 100 (short-lag regime, recent data is from the same season):
   - Compute d0 = target_end_date - 364 days.
   - Find val_d0 and val_d0_28 (at d0 - 28 days).
   - If both exist and val_d0_28 > 0: prediction = most_recent * (val_d0 / val_d0_28).
   - Fallback: val_d0 if available, else mean of last 3 observations.
5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: In the long-lag regime (last observation > 100 days before target), the
recent data comes from a completely different season (e.g., spring values for a fall target).
The seasonal ratio mechanism (scaling a spring level by last year's slope) is unreliable
because the slope spans an entire seasonal transition. The direct 52-week analogue value
directly estimates the target season's level from last year's same-calendar-period observation.
In the short-lag regime, the recent data is from the same season as the target, so scaling
by a seasonal ratio is appropriate.

Material deviation: For the short-lag case (lag_days <= 100), this uses a single-ratio
approach (val_d0 / val_d0_28) rather than the parent's multi-point ratio (averaging
ratios at 14, 42, 70-day offsets). This follows the planner direction exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag_days: how far the last observation is from the target
        last_observed_date = df["date"].iloc[-1]
        lag_days = (pd.Timestamp(target_end_date) - last_observed_date).days

        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        if lag_days > 100:
            # Long-lag regime: use direct 52-week analogue
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            if val_d0 is not None:
                prediction = val_d0
            else:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Short-lag regime: use single-ratio approach
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            d0_28 = d0 - pd.Timedelta(days=28)
            val_d0_28 = find_value_at_date(df, d0_28, max_diff_days=14)

            most_recent = float(df["admissions"].iloc[-1])

            if val_d0 is not None and val_d0_28 is not None and val_d0_28 > 0:
                prediction = most_recent * (val_d0 / val_d0_28)
            elif val_d0 is not None:
                prediction = val_d0
            else:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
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
