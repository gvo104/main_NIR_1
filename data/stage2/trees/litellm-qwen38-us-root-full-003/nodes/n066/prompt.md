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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "Replacing the single last observation with the mean of the last 3 weeks as the persistence component reduces variance from single-week noise. On the 28 short-lag origins where the seasonal trajectory is relatively smooth, a 3-week average is a more stable estimate of the current level, lowering MAE.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_obs_date).days. 3. Find the annual analogue as in the parent (closest row to target_end_date - 364 days, within 28-day tolerance). 4. Short-lag branch (gap_days <= 28): compute recent_level = mean of the last min(3, n) observations from history. If has_analogue: w_persist = 0.5 + 0.01*(28 - gap_days); prediction = w_persist * recent_level + (1 - w_persist) * analogue_admissions. Else: prediction = recent_level. 5. Long-lag branch (gap_days > 28): unchanged from parent (pure analogue or 0.0 fallback). 6. Clip to nonnegative finite. Required inputs: history.csv, task.json. Fallback: if n < 3, use mean of all available observations as recent_level.", "rationale": "In the short_lag case, the last 3 weeks (1070, 1440, 2516) show a rising trajectory but the single last value (2516) may overstate the level if the rate of increase is decelerating. The 3-week mean (1675) is more robust to single-week volatility while still reflecting the recent regime.", "title": "Three-Week Average Level Blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "prediction = 0.64 * mean(1070, 1440, 2516) + 0.36 * 4387 = 0.64*1675.3 + 0.36*4387 ≈ 2651"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5086.7177142857145. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Recency-Weighted Persistence-Seasonal Blend for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days) within 28-day tolerance.
- Short-lag (gap_days <= 28):
    w_persist = 0.5 + 0.01 * (28 - gap_days)
    prediction = w_persist * last_obs + (1 - w_persist) * analogue
  This gives w_persist = 0.64 for gap=14 (the dominant case with 28 origins),
  and w_persist = 0.5 for gap=28 (matching the parent).
- Long-lag (gap_days > 28): prediction = analogue (unchanged from parent).
- Fallback: if no analogue within 28 days, use last_obs for short-lag and 0.0 for long-lag.
- Clip to nonnegative finite.

Applicability: The parent's equal 50/50 blend (MAE 5423) already outperforms pure
persistence (MAE 6332). However, when the last observation is very recent (gap=14,
which covers 28 of 35 origins), it is highly informative about next week's level.
Shifting the blend weight from 0.5 to 0.64 on persistence reduces reliance on a
year-old seasonal point that may be misaligned due to inter-seasonal variability.

Deviation from parent: Replaces the fixed 0.5/0.5 blend in the short-lag branch with
a recency-weighted formula that increases persistence weight linearly as gap_days
decreases from 28 to 0. The long-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Find annual analogue: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        if min_diff_days <= 28:
            analogue_admissions = float(history["admissions"].iloc[idx])
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: recency-weighted blend
            if has_analogue:
                w_persist = 0.5 + 0.01 * (28 - gap_days)
                prediction = (
                    w_persist * last_obs_admissions
                    + (1 - w_persist) * analogue_admissions
                )
            else:
                prediction = last_obs_admissions
        else:
            # Long-lag branch: pure annual analogue
            if has_analogue:
                prediction = analogue_admissions
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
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
