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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "The raw annual analogue assumes the current season has the same intensity as last year. By computing the ratio of recent observations to their own annual analogues (measuring current-season intensity relative to last year), we can scale the target's annual analogue to reflect whether this season is running above or below last year's level. Expected benefit: 50-200 MAE reduction on the 7 long-lag origins when seasonal intensity differs year-over-year.", "implementation_instructions": "Read history.csv and task.json. Compute target_lag_days. If target_lag_days > 14 (long-lag): (1) Find the target's annual analogue: the row in history closest to target_end_date - 364 days. Call its value A. (2) For each of the last 4 observations, find its own annual analogue (row closest to obs_date - 364 days) in the history. If found, compute ratio_i = obs_value / analogue_value. (3) Compute the median ratio R from the available ratios. (4) If at least 2 ratios are available and R is between 0.5 and 2.0, the forecast is A * R. Otherwise, fall back to A (the raw annual analogue). (5) If fewer than 55 total rows, fall back to median of all observations. If target_lag_days <= 14: use persistence (last observed value), same as parent. Fallback for zero rows: 0.0. One row: that value. Ensure output is finite and nonnegative.", "rationale": "In the long_lag case, the last observation is 2024-04-27 (2337) and the annual analogue for the target is 2023-11-18 (3422). The recent spring values (5911, 5445, 4951, 3957, 2860, 2337) are from a post-peak decline. If we can find their corresponding 2023 spring analogues in the history, the ratio tells us whether 2024 is running hotter or cooler than 2023, allowing us to adjust the November forecast accordingly.", "title": "Seasonal-ratio adjusted annual analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-13", "2024-04-27"], "expected": "The annual analogue for target 2024-11-16 is 2023-11-18 (3422). The forecast equals 3422 * R where R is the median ratio of recent spring values to their 2023 spring analogues; if fewer than 2 valid ratios exist, forecast equals 3422 exactly."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Regime-switch forecasting for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
  Rationale: When the target is within 2 weeks of the last observation, the
  seasonal state has not shifted significantly, making the most recent value
  a stronger predictor than the annual analogue.
- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). Rationale: When the target is far from the
  last observation, the recent value belongs to a different season, and the
  same-period-last-year value better captures the seasonal level.

Fallback: If history has fewer than 55 rows in the long-lag regime, use the
median of all observations. If history has 0 rows, predict 0.0. If 1 row,
use that value regardless of lag.

Expected MAE improvement over parent (pure annual analogue): concentrated on
the 28 short-lag origins where persistence should outperform a stale seasonal
reference.
"""

import json
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: annual analogue
            if n_rows >= 55:
                target_minus_52 = target_end_date - pd.Timedelta(days=364)
                date_diffs = (df["date"] - target_minus_52).abs()
                idx = date_diffs.idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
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
