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

sample_id: n034. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d000", "hypothesis": "Averaging the 52-week ratio over the last 3-4 weeks reduces single-week noise in the inter-annual level estimate, yielding more stable predictions at the 28 short-lag origins where the parent's single-week ratio can be distorted by one anomalous week.", "implementation_instructions": "Modify the short-lag branch (lag_days <= 28). Instead of computing a single ratio from the last observation, iterate over the last min(4, n) rows. For each row i, compute its 52-week-prior date (row_date - 364 days) and find the closest observation within 14 days using find_closest. If both the current value and the prior value exist and the prior value > 0, record the ratio current/prior. Compute the arithmetic mean of all valid ratios. Multiply this mean ratio by the prior-year target value (find_closest at target - 52 weeks). Fallbacks: if fewer than 2 valid ratios are found, fall back to the parent's single-week ratio; if no valid ratios, use prior_target_val directly; if prior_target_val is None, use median of last min(12,n) observations; if n==0, prediction=0. Clamp to [0, inf].", "rationale": "The recent short_lag values (2, 79, 46, 63, 95, 182) show high week-to-week variability. The parent's ratio 182/427≈0.43 relies on a single week; if that week is atypically high or low relative to its prior-year counterpart, the prediction is biased. Averaging over 3-4 weeks smooths this out while preserving the seasonal-ratio mechanism.", "title": "Multi-week ratio averaging for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction is the prior-year target 534 multiplied by the mean of at least 2 weekly ratios (each week's value divided by its 52-week-prior value). The most recent ratio is 182/427≈0.426. Expected prediction in range [150, 350]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 343.0133117760015. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
52-week seasonal-ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Use the 52-week-prior
  target value adjusted by the ratio of the latest observed week to its own
  52-week-prior anchor. This captures inter-annual level shifts while avoiding
  least-squares trend overshoot on short horizons.
- Long-lag (target more than 28 days beyond last observation): Use the
  52-week-prior target value directly.

The 'closest' function finds the nearest history date within 14 calendar days
of a given date (ties broken by earliest date).

Fallbacks:
- If prior_anchor_val is None or <= 0: use prior_target_val directly.
- If prior_target_val is None: use median of last min(12, n) observations.
- If n == 0: prediction = 0.

Control check (n016):
- last_date=2024-11-09, last_val=182, target_end_date=2024-11-23, lag=14d
- prior_target = 2024-11-23 - 52w = 2023-11-25 -> closest obs 2023-11-25 -> 534
- prior_anchor = 2024-11-09 - 52w = 2023-11-11 -> closest obs 2023-11-11 -> 427
- prediction = 534 * 182 / 427 ≈ 227.6
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Ties broken by earliest date. Returns admissions value (float) or None."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff.days > max_days:
        return None
    # Among all rows within max_days, find the closest to target_date
    # Tie: choose earliest date
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    diffs = (candidates["date"] - target_date).abs()
    min_diff_val = diffs.min()
    tied = candidates[diffs == min_diff_val]
    if len(tied) > 1:
        tied = tied.sort_values("date")
    return float(tied["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= cutoff].sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            prior_target_val = find_closest(df, target - pd.Timedelta(weeks=52))
            prior_anchor_val = find_closest(df, last_date - pd.Timedelta(weeks=52))

            if prior_target_val is not None:
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    prediction = prior_target_val * last_val / prior_anchor_val
                else:
                    prediction = prior_target_val
            else:
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())
        else:
            prior_target_val = find_closest(df, target - pd.Timedelta(weeks=52))
            if prior_target_val is not None:
                prediction = prior_target_val
            else:
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

    if not np.isfinite(prediction) or prediction < 0:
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
