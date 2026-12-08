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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "The parent discards the slope of the recent trajectory, using only the last point scaled by a seasonal ratio. For short-lag origins (28/35), fitting a linear trend to the last 6 weeks and projecting to target_end_date captures acceleration/deceleration that a single-point ratio misses. Blending the trend projection with the 52-week seasonal naive at 50/50 for short lag, and falling back to seasonal-naive-dominant for long lag, should reduce MAE by exploiting the recent slope signal.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write prediction 0. 3. Compute last_date, last_val. 4. Take the last min(8, n) observations. Fit OLS linear regression: y = a + b*x where x is weeks from first of these points (x=0,1,2,...). 5. Compute x_target = (target_end_date - first_of_window_date).days / 7.0. trend_pred = a + b * x_target. Clamp trend_pred to [0, 50000]. 6. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target. 7. Compute lag_days = (target_end_date - last_date).days, clamped to [0,400]. 8. If lag_days <= 30 and y52_target is not None: pred = 0.5 * trend_pred + 0.5 * y52_target. 9. Else if y52_target is not None: weight = 14.0/(14.0 + lag_days); pred = weight * y52_target + (1-weight) * last_val. 10. Else: pred = last_val. 11. Clamp pred to [0, 50000]. Write to ./working/prediction.json.", "rationale": "In the short_lag case, recent values are 287, 261, 548, 1070, 1440, 2516 showing strong acceleration. A linear trend over 6 weeks projects well above last_val=2516, while the seasonal ratio gives ~3976. The true target likely reflects continued acceleration. The parent's single-point ratio cannot distinguish between steady rise and accelerating rise; the trend can.", "title": "Trend-projected seasonal blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "lag_days=203 > 30, so the long-lag branch is taken. y52_target=3422 (from 2023-11-18). weight=14/(14+203)=0.0645. pred = 0.0645*3422 + 0.9355*2337 ≈ 2408. Prediction is dominated by last_val=2337, close to but slightly above it, and well below y52_target=3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5552.4867062107805. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio trajectory for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the final row.
  4. Compute t52_target = target_end_date - 364 days; find nearest observation within 14 days → y52_target.
  5. Compute t52_last = last_date - 364 days; find nearest observation within 14 days → y52_last.
  6. Fallback: if y52_last < 100 or either seasonal point is unavailable, fall back to
     parent's blend: weight = 14/(14+lag), pred = (1-w)*last_val + w*y52_target.
  7. Otherwise compute ratio = y52_target / y52_last; pred = last_val * ratio.
  8. Clamp pred to [0, 50000].
  9. Write prediction to ./working/prediction.json.

Rationale: Multiplying the last observation by the ratio of seasonal values at
target-time vs last-observation-time captures the direction and acceleration of
the flu season. For short-lag origins where flu is rising (ratio > 1), this yields
a higher and more accurate prediction than the parent's linear blend. The ratio
mechanism naturally amplifies when the season is accelerating and dampens when
declining, which is more informative than a fixed-weight linear blend for the
28 short-lag validation origins.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(dates, values, target_date, max_days=14):
    """Find the value of the observation nearest to target_date within max_days."""
    n = len(dates)
    if n == 0:
        return None
    idx = dates.get_indexer([target_date], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_date).days)
        if diff_days <= max_days:
            return float(values[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = float(values[-1])

    # Step 4: Find seasonal value at target time (52 weeks before target_end_date)
    t52_target = target_end_date - pd.Timedelta(days=364)
    y52_target = find_nearest_value(dates, values, t52_target, max_days=14)

    # Step 5: Find seasonal value at last observation time (52 weeks before last_date)
    t52_last = last_date - pd.Timedelta(days=364)
    y52_last = find_nearest_value(dates, values, t52_last, max_days=14)

    # Compute lag_days for fallback
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Step 6: Check if we can use the ratio mechanism
    use_ratio = y52_target is not None and y52_last is not None and y52_last >= 100.0

    if use_ratio:
        # Step 7: Seasonal ratio trajectory
        ratio = y52_target / y52_last
        pred = last_val * ratio
    else:
        # Fallback: parent's lag-decayed blend
        if y52_target is None:
            y52_target = last_val
        weight = 14.0 / (14.0 + lag_days)
        pred = (1.0 - weight) * last_val + weight * y52_target

    # Step 8: Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0
    if pred > 50000.0:
        pred = 50000.0

    # Step 9: Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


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
