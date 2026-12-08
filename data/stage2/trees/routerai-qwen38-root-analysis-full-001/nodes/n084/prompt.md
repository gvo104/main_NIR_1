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

sample_id: n084. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d000", "hypothesis": "For short-lag origins the last 6-8 observations capture the current season's momentum. A linear trend projected to target_end_date better represents the expected level than the single last observation, which lags the trajectory by up to 2 weeks. Blending this trend projection with the 52-week seasonal point should reduce MAE on the 28 short-lag origins where the season is in a strong rising or falling phase.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write 0. 3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0. 4. If lag_days > 60: use the parent's seasonal-dominant logic (weight = max(14/(14+lag), 0.5) if a distinct y52 exists, else 14/(14+lag)); pred = (1-w)*last_val + w*y52. 5. If lag_days <= 60 (short-lag path): a. Find y52 as the nearest observation within 14 days of (target_end_date - 364 days); fallback y52 = last_val. b. Take the last K=8 observations (or all if fewer). Fit OLS linear regression: x = day-indices (0..K-1), y = admissions. c. Project to target: x_target = (target_end_date - date_of_first_fitted_obs).days / 7.0. trend_pred = intercept + slope * x_target. Clamp trend_pred to >= 0. d. If K < 4, set trend_pred = last_val (fallback). e. pred = 0.5 * trend_pred + 0.5 * y52. 6. Clamp final pred to non-negative finite. 7. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed input the recent six values (287, 261, 548, 1070, 1440, 2516) show a steep upward trajectory. The parent uses only the last value (2516) as the non-seasonal component, ignoring that the trend projects well above 2516 two weeks later. The 52-week point (4387 at 2023-11-25) is from last year's peak. A trend-based non-seasonal component should land between the two, closer to the true target than either alone.", "title": "Linear trend extrapolation blended with 52-week seasonal", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction > 3451.5 (the parent's 0.5*2516+0.5*4387), because the linear trend projected 2 weeks forward from the steeply rising recent values exceeds the last observation 2516, making the blended result exceed the parent's blend."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5464.157142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-dominant weight for long-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the most recent observation.
  4. Compute t52 = target_end_date - 364 days (52 weeks). Find the nearest observation
     within 14 days of t52 → y52. If unavailable, set y52 = last_val.
  5. Compute lag_days = (target_end_date - last_date).days, clamped to >= 0.
  6. Compute base_weight = 14.0 / (14.0 + lag_days).
  7. If lag_days > 60 and y52 != last_val (a distinct seasonal point was found),
     set weight = max(base_weight, 0.5). Otherwise weight = base_weight.
  8. pred = (1.0 - weight) * last_val + weight * y52.
  9. Clamp to non-negative finite. Write to ./working/prediction.json.

Rationale:
  For long-lag origins (gap > 60 days), the last observation is often from a different
  flu season (e.g., spring tail) while the 52-week seasonal point is from the same season
  (winter) as the target. The parent's weight 14/(14+lag) ≈ 0.06 gives 94% weight to the
  irrelevant spring value. Raising the minimum seasonal weight to 0.5 when a valid distinct
  seasonal point exists should substantially reduce MAE on long-lag origins.

Control trace (target_end_date=2024-11-16, last_date=2024-04-27, last_val=2337,
y52=3422 at 2023-11-18): lag_days=203, base_weight=14/217≈0.0645, since lag>60 and
y52!=last_val, weight=max(0.0645,0.5)=0.5, pred=0.5*2337+0.5*3422=2879.5 > 2800. ✓
"""

import json
import os
import math
import pandas as pd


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
    last_val = values[-1]

    # Compute 52-week target
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find nearest observation to target_52w
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Compute base blend weight
    base_weight = 14.0 / (14.0 + lag_days)

    # Seasonal-dominant adjustment for long-lag origins
    if lag_days > 60 and abs(y52 - last_val) > 1e-9:
        weight = max(base_weight, 0.5)
    else:
        weight = base_weight

    # Blend
    pred = (1.0 - weight) * last_val + weight * y52

    # Clamp to non-negative finite
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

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
