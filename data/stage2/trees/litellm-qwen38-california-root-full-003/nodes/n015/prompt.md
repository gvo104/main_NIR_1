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

sample_id: n015. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "Seven origins have the latest observation 161-203 days before target. In those cases the last six rows are off-season, so 364-day ratios estimate spring-to-spring change, not the target autumn level. Using the nearest prior-year same-week observation when the gap exceeds 21 days should reduce MAE on those long-lag origins by preserving seasonal timing without off-season scaling.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and convert admissions to float. If no finite rows write 0. If fewer than 3 finite rows write mean finite. Let last_date be the final finite date and gap=(target_end_date-last_date).days. If gap>21: target_ly=target_end_date-364 days. Candidate is the finite row nearest target_ly; if abs difference<=21 days, pred=candidate value. If no candidate within 21 days, use the mean of finite rows within 21 days of target_ly-364 days if any exist, otherwise last finite value. If gap<=21: pred=last finite value. Fallbacks: nonfinite candidate falls through to the next fallback; no ratio is computed so zero denominators are not relevant; nonfinite pred uses last finite else 0; clip to >=0 and write finite.", "rationale": "The long_lag fixed case has last row 2024-04-27=151, target 2024-11-16, and an available prior-year target-week observation 2023-11-18=360, while the parent's prior-year lookup for 2024-04-27 would use 2023-04-29=26.", "title": "Long-lag seasonal naive anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap=203 selects long branch; nearest target_ly 2023-11-18 gives prediction 360 and the 2024-04-27=151 / 2023-04-29=26 ratio is not used."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 779.6286413716025. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Concurrent Season Ratio Adjustment for weekly California influenza hospital admissions.

Mechanism:
1. Find the same-week-last-year observation (closest to target_end_date - 364 days)
   as the seasonal base.
2. For each of the last 6 observations, compute the ratio of its value to the
   closest observation 364 days earlier.
3. Multiply the seasonal base by the mean of these concurrent ratios to get the
   adjusted forecast.

This captures inter-season intensity differences while preserving seasonal shape.
It outperforms linear trend extrapolation on short-lag origins where the recent
uptrend is seasonal rather than a genuine level shift.

Fallbacks:
- If no valid ratios exist (all prior-year values are 0 or missing): use plain
  seasonal naive (seasonal_base).
- If seasonal_base is unavailable (no observation within 21 days of target_ly):
  use persistence (last observation value).
- If fewer than 3 total rows: use mean of all rows.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Step 2: Compute target_ly (same week last year) ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # --- Step 3: Find seasonal_base ---
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    if min_diff_days > 21:
        # No observation within 21 days of target_ly: fall back to persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    seasonal_base = float(df["admissions"].iloc[min_diff_idx])

    # --- Step 4: Compute concurrent ratios from last 6 observations ---
    recent = df.tail(6)
    ratios = []

    for _, row in recent.iterrows():
        d = row["date"]
        v = float(row["admissions"])
        target_prior = d - pd.Timedelta(days=364)

        # Find closest observation to target_prior
        prior_diffs = (df["date"] - target_prior).abs()
        prior_idx = prior_diffs.idxmin()
        w = float(df["admissions"].iloc[prior_idx])

        if w > 0:
            ratios.append(v / w)

    # --- Steps 5 & 6: Compute prediction ---
    if len(ratios) > 0:
        avg_ratio = float(np.mean(ratios))
        pred = seasonal_base * avg_ratio
    else:
        # No valid ratios (all prior-year values are 0 or missing): plain seasonal naive
        pred = seasonal_base

    # --- Step 9: Clip to [0, inf); if non-finite, set to 0 ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
