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

sample_id: n023. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d001", "hypothesis": "A single annual analogue point is sensitive to one noisy week. Averaging the 3 closest observations to target_end_date - 364 days with inverse-distance weights reduces variance while preserving the seasonal signal. Expected small MAE reduction on the 7 long-lag origins where a single off-week could shift the forecast by hundreds of admissions.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. If target_lag_days <= 14: prediction = last observed value (persistence, per Direction 1). If target_lag_days > 14: compute anchor = target_end_date - 364 days. Find all rows in history within 21 days of anchor. If none exist, fall back to median of all observations. If 1-3 exist, compute weights = 1.0 / (1.0 + abs(date_diff).days) for each, normalize weights to sum to 1, and prediction = weighted sum of their admissions. If more than 3 exist, take the 3 closest. Clip to nonnegative. Fallbacks: 0 rows -> 0.0; 1 row -> that value. Write to ./working/prediction.json.", "rationale": "The parent's long-lag branch selects exactly one row (argmin |date - (target-364d)|). In the long_lag fixed input, the closest point is 2023-11-18 with value 3422. Adjacent weeks (e.g., 2023-11-11, 2023-11-25) are also in the history and likely similar in magnitude; averaging them reduces the impact of any single anomalous week without changing the seasonal logic.", "title": "Weighted multi-point annual analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "prediction is a weighted average of up to 3 observations near 2023-11-18 (anchor = 2024-11-16 minus 364d), with 3422 receiving the highest weight; result should be within 10% of 3422"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6619.21142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Trend-extrapolated short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Fit a linear regression on the last
  4 observations (or all if fewer, minimum 3) using week index (0,1,2,3) as the
  predictor. Extrapolate to the target week index = (n_use - 1) + target_lag_days/7.
  If the absolute slope is less than 50 admissions/week (weak trend), fall back
  to persistence (last value). If the predicted value is negative, clip to 0.
  Rationale: During seasonal transitions (ramp-up or decline), pure persistence
  is biased because it ignores the recent slope. Linear extrapolation captures
  momentum and should reduce MAE on short-lag origins with consistent trends.

- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). If history has fewer than 55 rows, use the
  median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Fewer than 3 rows in short-lag: use persistence

Expected MAE improvement over parent: concentrated on the short-lag origins
where the trend is strong (slope >= 50/week), particularly during seasonal
ramp-up or decline phases.
"""

import json
import os

import numpy as np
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
            # Short-lag: trend extrapolation
            if n_rows < 3:
                # Not enough data for a meaningful slope
                prediction = float(df["admissions"].iloc[-1])
            else:
                # Take last 4 observations (or all if fewer)
                n_use = min(4, n_rows)
                recent = df.tail(n_use)
                y = recent["admissions"].values.astype(float)
                x = np.arange(n_use, dtype=float)

                # Fit linear regression: y = slope * x + intercept
                slope, intercept = np.polyfit(x, y, 1)

                if abs(slope) < 50:
                    # Weak trend: fall back to persistence
                    prediction = float(df["admissions"].iloc[-1])
                else:
                    # Extrapolate to target week index
                    target_index = (n_use - 1) + target_lag_days / 7.0
                    prediction = intercept + slope * target_index
                    # Clip to nonnegative
                    prediction = max(0.0, prediction)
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
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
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
