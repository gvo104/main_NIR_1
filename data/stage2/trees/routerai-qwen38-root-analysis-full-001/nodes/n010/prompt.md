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

sample_id: n010. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d000", "hypothesis": "During seasonal transitions (ramp-up or decline), pure persistence is biased because it ignores the recent slope. A linear extrapolation of the last 4 observations to target_end_date captures momentum and should reduce MAE on the 28 short-lag origins where the trend is consistent. Expected benefit: 30-80 MAE reduction on short-lag origins with strong trends.", "implementation_instructions": "Read history.csv and task.json. Compute target_lag_days = (target_end_date - last_observed_date).days. If target_lag_days <= 14 (short-lag): take the last 4 observations (or all if fewer). Fit a simple linear regression of admissions vs. week_index (0,1,2,3) using numpy.polyfit. Extrapolate to the week index corresponding to target_end_date (i.e., index = 3 + target_lag_days/7). If the predicted value is negative, clip to 0. If the absolute slope is less than 50 admissions/week (weak trend), fall back to persistence (last value). If fewer than 3 rows, use persistence. If target_lag_days > 14 (long-lag): use the same annual analogue logic as the parent (value closest to target_end_date - 364 days, fallback to median if < 55 rows). Fallback for zero rows: predict 0.0. Fallback for one row: predict that value. Ensure output is finite and nonnegative.", "rationale": "The short_lag case shows recent values 287, 261, 548, 1070, 1440, 2516 with a clear accelerating upward trend. Persistence gives 2516, but the linear slope over the last 4 points is approximately (2516-548)/3 ≈ 656/week, so 2 weeks ahead the extrapolation gives ~3828, which is closer to the annual analogue (4387) and likely closer to the true November peak value.", "title": "Trend-extrapolated short-lag forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Forecast exceeds 2516 (persistence) because the linear slope over the last 4 points is strongly positive (~656/week), yielding a value in the range 3500-4500."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
