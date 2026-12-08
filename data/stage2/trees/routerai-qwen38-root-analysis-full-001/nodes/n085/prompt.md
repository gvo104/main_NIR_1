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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "A full seasonal decomposition using all available history estimates level, trend, and a 52-week seasonal shape simultaneously. For short-lag origins (2-week horizon) this should outperform the two-point blend because it captures the intra-seasonal position and recent level shift. For long-lag origins the multi-step forecast becomes unreliable, so fall back to the parent's seasonal-dominant blend.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. If history is empty, write 0. 3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0. 4. If lag_days > 28: use the parent's seasonal-dominant logic (same as parent code: find y52, compute weight with the >60-day adjustment, blend). 5. If lag_days <= 28 (short-lag path): a. Build a pandas Series indexed by date with admissions values. b. Compute steps = round((target_end_date - last_date).days / 7). c. Try: from statsmodels.tsa.holtwinters import ExponentialSmoothing; fit with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'. Forecast `steps` periods ahead. Take the last forecast value as model_pred. d. Fallback: if the model raises any exception, or history has fewer than 104 rows, or model_pred is non-finite or negative, set model_pred = last_val. e. Also compute y52 (nearest obs within 14 days of target_end_date - 364d; fallback last_val). f. pred = 0.6 * model_pred + 0.4 * y52. 6. Clamp pred to non-negative finite. 7. Write to ./working/prediction.json.", "rationale": "The parent discards all but two data points (last observation and one 52-week reference). With 111 rows of history in the short_lag case, the seasonal shape, current level, and trend are all estimable. The recent rows show the season rising from 287 to 2516 over 6 weeks; a fitted model would encode this trajectory in its level and trend parameters rather than relying on a single endpoint.", "title": "Seasonal exponential smoothing (Holt-Winters additive, period 52)", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "prediction equals 2879.5 (the parent's seasonal-dominant result: 0.5*2337 + 0.5*3422), because lag_days=203 > 28 triggers the fallback to the parent's blend logic with weight=max(14/217, 0.5)=0.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
