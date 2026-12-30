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

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "The 4-week equal-weight arithmetic mean dilutes the most informative recent ratio with older, less relevant ones. Using the geometric mean of only the last 2 valid ratios preserves the recency signal while adding minimal smoothing. Expected to recover MAE toward n016's 343 level since the most recent ratio dominates the forecast.", "implementation_instructions": "In the short-lag branch (lag_days <= 28): (1) Compute prior_target_val = find_closest(df, target - 364d). (2) Iterate over the last min(2, n) rows. For each, compute prior_date = row_date - 364d, find prior_val via find_closest. If prior_val > 0, record ratio = row_val / prior_val. (3) If at least 1 valid ratio exists, compute geo_mean = exp(mean(log(ratios))). prediction = prior_target_val * geo_mean. (4) If prior_target_val is None, fall back to median of last min(12,n) observations. (5) If n == 0, prediction = 0. For long-lag, keep the parent's logic (prior-year target directly, fallback to median). All existing fallbacks for zero denominators and missing values are preserved.", "rationale": "n016 (single-week ratio) achieved MAE 343.01 while n034 (4-week arithmetic mean) achieved 431.68, a regression of ~89 MAE. The 28 short-lag origins dominate the score, and the most recent ratio best captures the current season's relative intensity.", "title": "Geometric mean of last 2 ratios", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Two valid ratios computed from 2024-11-09 (182/427≈0.426) and 2024-11-02 (95/prior). Geometric mean ≈ 0.40-0.45. Prediction = 534 * geo_mean, expected in range [190, 280]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 431.6761207980635. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week ratio averaging for short-lag seasonal-ratio forecast.

Mechanism:
- Short-lag (target within 28 days of last observation): Instead of using a
  single ratio from the last observation, iterate over the last min(4, n) rows.
  For each row, compute its 52-week-prior date (row_date - 364 days) and find
  the closest observation within 14 days. If both the current value and the
  prior value exist and the prior value > 0, record the ratio current/prior.
  Compute the arithmetic mean of all valid ratios. Multiply this mean ratio by
  the prior-year target value (find_closest at target - 52 weeks).

  Fallbacks:
  - If fewer than 2 valid ratios are found, fall back to the parent's
    single-week ratio (prior_target_val * last_val / prior_anchor_val).
  - If no valid ratios, use prior_target_val directly.
  - If prior_target_val is None, use median of last min(12, n) observations.
  - If n == 0, prediction = 0.

- Long-lag (target more than 28 days beyond last observation): Use the
  52-week-prior target value directly.

Control check (n034):
- last_date=2024-11-09, last_val=182, target_end_date=2024-11-23, lag=14d
- prior_target = 2024-11-23 - 364d = 2023-11-25 -> closest obs 2023-11-25 -> 534
- Last 4 rows: 2024-10-19(46), 2024-10-26(63), 2024-11-02(95), 2024-11-09(182)
- For 2024-11-09: prior_date = 2023-11-11 -> closest obs 2023-11-11 -> 427
  ratio = 182/427 ≈ 0.426
- If at least 2 valid ratios found, prediction = 534 * mean(ratios)
- Expected prediction in range [150, 350]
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
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))

            # Multi-week ratio averaging over last min(4, n) rows
            k = min(4, n)
            recent = df.iloc[-k:]
            ratios = []

            for i in range(len(recent)):
                row_date = recent["date"].iloc[i]
                row_val = float(recent["admissions"].iloc[i])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = find_closest(df, prior_date)
                if prior_val is not None and prior_val > 0:
                    ratios.append(row_val / prior_val)

            if len(ratios) >= 2:
                # Main mechanism: mean of multi-week ratios
                mean_ratio = float(np.mean(ratios))
                if prior_target_val is not None:
                    prediction = prior_target_val * mean_ratio
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
            else:
                # Fallback: parent's single-week ratio
                prior_anchor_val = find_closest(df, last_date - pd.Timedelta(days=364))
                if prior_target_val is not None:
                    if prior_anchor_val is not None and prior_anchor_val > 0:
                        prediction = prior_target_val * last_val / prior_anchor_val
                    else:
                        prediction = prior_target_val
                else:
                    k2 = min(12, n)
                    prediction = float(df["admissions"].iloc[-k2:].median())
        else:
            # Long-lag: use prior-year target directly
            prior_target_val = find_closest(df, target - pd.Timedelta(days=364))
            if prior_target_val is not None:
                prediction = prior_target_val
            else:
                k2 = min(12, n)
                prediction = float(df["admissions"].iloc[-k2:].median())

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
