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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "The inter-annual ratio computed from a spring (April) observation does not reliably transfer to a fall/winter (November) target. Damping the ratio toward 1.0 (blending with the raw prior-year value) should reduce overcorrection on the 7 long-lag origins, recovering the performance gap between n016 (343.01) and n035 (361.91).", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days = (target_end_date - last_observed_date).days. If lag_days <= 28 (short-lag): use the parent's mechanism unchanged (prior_target * last_val / prior_anchor). If lag_days > 28 (long-lag): compute ratio = last_val / prior_anchor_val (fallback: ratio=1.0 if prior_anchor is None or <=0). Compute damped_ratio = 0.5 * 1.0 + 0.5 * ratio. prediction = prior_target_val * damped_ratio. If prior_target_val is None: use median of last min(12, n) observations. If n==0: prediction=0. Ensure prediction is finite and nonnegative (clip to 0 otherwise). Write to ./working/prediction.json.", "rationale": "n016 (MAE 343.01) outperformed n035 (MAE 361.91) by 18.9 points. The only structural difference is the long-lag treatment (7 of 35 origins). The unified ratio in n035 applies an April-to-April level shift to a November target, which likely overcorrects because seasonal intensity varies independently across the year.", "title": "Damped seasonal ratio for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction = 0.5*373 + 0.5*(373*150/110) = 186.5 + 254.3 = 440.8, which is strictly between the no-adjustment value 373 and the full-ratio value 508.6"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 361.9120130747028. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
52-week seasonal-ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Both short-lag (target within 28 days of last observation) and long-lag
  (target more than 28 days beyond last observation) use the same ratio
  adjustment: prior_target_val * last_val / prior_anchor_val.
  This captures inter-annual level shifts uniformly across all horizons.

- prior_target_val: closest observation to (target_end_date - 52 weeks)
- prior_anchor_val: closest observation to (last_observed_date - 52 weeks)
- last_val: the most recent observed admissions value

The 'closest' function finds the nearest history date within 14 calendar days
of a given date (ties broken by earliest date).

Fallbacks:
- If prior_anchor_val is None or <= 0: use prior_target_val directly.
- If prior_target_val is None: use median of last min(12, n) observations.
- If n == 0: prediction = 0.

Control check (n016-d001):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 -> closest obs 2023-11-18 -> 373
- prior_anchor = 2024-04-27 - 52w = 2023-04-30 -> closest obs 2023-04-29 -> 110
- prediction = 373 * 150 / 110 ≈ 508.6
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

        # Unified ratio mechanism for all lags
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
