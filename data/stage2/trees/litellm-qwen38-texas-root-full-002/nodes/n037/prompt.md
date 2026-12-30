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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "Replacing the ratio-adjusted blend with the raw prior-year target value alone should reduce long-lag MAE because the single-pair ratio (150/110=1.36) inflates the forecast beyond the prior-year level; when the true inter-annual ratio is near 1, the unadjusted prior-year value has lower absolute error.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and issue_date. 2. Read ./input/history.csv, parse dates, sort by date. 3. Filter to date <= min(issue_date, target_end_date). 4. If no rows, prediction=0.0. 5. Compute lag_days = (target_end_date - last_date).days. 6. If lag_days <= 28: prediction = last observation (persistence). 7. If lag_days > 28: compute prior_target_date = target_end_date - 52 weeks. Find the observation in history closest to prior_target_date within 14 calendar days (tie-break: earliest date). If found, prediction = that observation's admissions. If not found, prediction = median of last min(12, n) observations. 8. Clamp: if not finite or < 0, set to 0.0. 9. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the parent computes ratio=150/110≈1.36 and outputs 0.5*373+0.5*508.6≈441. The raw prior-year value is 373. Since n000 (persistence, MAE 514.29) beats the parent (539.25), the ratio-adjusted blend is adding error; removing the ratio while retaining the seasonal anchor should land between persistence and the parent, likely closer to n000's level.", "title": "Raw prior-year seasonal for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "prediction equals 373 (the prior-year target value from 2023-11-18, which is 52 weeks before target 2024-11-16)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 539.2493506493506. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Persistence short-lag and bounded long-lag seasonal blend for weekly Texas
influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Use the last
  observation value directly (persistence). This avoids the added noise from
  trend extrapolation on very short horizons.
- Long-lag (target more than 28 days beyond last observation): Blend 50%
  prior-year target value with 50% ratio-adjusted prior-year target value.
  The ratio captures inter-annual level shifts by comparing the latest
  observation to its own prior-year equivalent. Blending with the raw prior
  target reduces single-week ratio variance.

Fallbacks:
- If prior_anchor_val is 0 or not found: use prior_target_val directly.
- If prior_target_val not found within 14 days: use median of last min(12, n)
  observations.
- If no observations at all: prediction = 0.

Deviation from parent:
- Replaced 6-week linear trend extrapolation with simple persistence for
  short-lag origins (trend added noise on 1-4 week horizons).
- Replaced pure ratio adjustment with 50/50 blend for long-lag origins to
  reduce variance from a single ratio estimate.
- Used 52 weeks (364 days) instead of 365 days for prior-year alignment to
  maintain weekly calendar consistency.

Control check (n017):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 → closest obs = 373
- prior_anchor = 2024-04-27 - 52w = 2023-04-29 → closest obs = 110
- ratio = 150/110 ≈ 1.3636; ratio_pred = 373 * 1.3636 ≈ 508.6
- prediction = 0.5*373 + 0.5*508.6 ≈ 440.8
"""

import json
import os

import numpy as np
import pandas as pd


def closest(df, d):
    """Find the nearest observation to date d within 14 calendar days.
    Tie-break: choose the earliest date. Returns admissions as float or None."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - d).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=14):
        return None
    candidates = df[diffs == min_diff]
    earliest_date = candidates["date"].min()
    return float(df.loc[df["date"] == earliest_date, "admissions"].iloc[0])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence
            prediction = last_val
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
        else:
            # Long-lag: bounded seasonal blend
            prior_target_date = target - pd.Timedelta(weeks=52)
            prior_anchor_date = last_date - pd.Timedelta(weeks=52)

            prior_target_val = closest(df, prior_target_date)
            prior_anchor_val = closest(df, prior_anchor_date)

            if prior_target_val is not None:
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    ratio = last_val / prior_anchor_val
                    ratio_pred = prior_target_val * ratio
                    prediction = 0.5 * prior_target_val + 0.5 * ratio_pred
                else:
                    prediction = prior_target_val
            else:
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
