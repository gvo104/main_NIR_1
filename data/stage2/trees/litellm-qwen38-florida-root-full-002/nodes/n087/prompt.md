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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "Averaging the seasonal ratio (target_analogue / lastobs_analogue) across all available year-offsets reduces the impact of a single anomalous flu season on the ratio. Expected effect: more stable ratio and lower MAE when 2+ years of history are available, since one year's unusually mild or severe peak no longer dominates.", "implementation_instructions": "In the short-gap branch, iterate y=1,2,3,... up to a maximum of 3. For each y, compute A_y = value closest to (target_end_date - 364*y) within ±7 days, and B_y = value closest to (last_obs_date - 364*y) within ±7 days. If A_y is not None and B_y > 0, record ratio_y = A_y / B_y. After the loop, if at least one valid ratio exists, prediction = last_obs_value * mean(valid_ratios). If no valid ratios, fall back to persistence. In the long-gap branch, similarly compute A_y for each y and average the valid A_y values to get A_avg, then use the existing gap-adaptive blend w*A_avg + (1-w)*last_obs_value. Fallback: if no valid A_y in long-gap, use persistence. Required inputs: history.csv, task.json.", "rationale": "The parent computes a single ratio A/B from one year (2023 in the short_lag case). With 111 rows of history spanning ~2.1 years (Sep 2022 to Nov 2024), a second year-offset (y=2, targeting Nov 2022) is available. Flu seasons vary substantially in peak height, so averaging ratios across years stabilizes the estimate.", "title": "Multi-year seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "With 111 rows (~Sep 2022 to Nov 2024), both y=1 (Nov 2023 analogues: 701 and 462) and y=2 (Nov 2022 analogues) are in history. The code should find 2 valid ratios and compute prediction = 347 * mean(ratio_2023, ratio_2022), which differs from the parent's 347 * ratio_2023 alone."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 368.6887395558419. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Gap-adaptive weight on annual analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch): use seasonal ratio (last_obs * A / B),
   where A is the value closest to target_end_date - 364d and B is the value
   closest to last_obs_date - 364d. Fallback to persistence if A or B missing
   or B == 0.
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days. Find A via
      find_closest_value (±7 days).
   b) Compute weight w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0).
   c) If A found: prediction = w * A + (1 - w) * last_obs_value.
   d) Fallback if A not found: persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Rationale: When the gap between last observation and target exceeds ~100 days,
the last observation is from a different season (e.g., April spring values vs
November peak) and is a poor level predictor. Increasing the weight on the
364-day analogue (same season as target) from 0.5 toward 0.9 as gap grows
anchors the forecast to the seasonally-relevant level.

Control check: gap=203, w=min(0.9, 0.5+0.4*175/100)=0.9,
prediction=0.9*652+0.1*266=613.4.
"""

import json
import math
import os
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].loc[min_diff_idx])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-gap branch: seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            prediction = last_obs_value * (A / B)
        else:
            # Fallback: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: gap-adaptive weight on annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_closest_value(df, analogue_date)

        if A is not None:
            # Weight increases from 0.5 at gap=28 to 0.9 at gap>=128
            w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0)
            prediction = w * A + (1 - w) * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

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
