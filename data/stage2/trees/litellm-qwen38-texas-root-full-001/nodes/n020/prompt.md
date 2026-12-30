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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "During rapid seasonal transitions (autumn upturns), the slope of the last two observations predicts the target better than a flat median. Extrapolating the slope to the target date and blending 50/50 with the seasonal anchor captures both momentum and seasonal level, reducing under-prediction during upturns.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Compute seasonal_naive identically to parent (364 days before target, fallback to nearest within ±7 days, then last obs). 4. If target_lag_days <= 14: compute slope = (last_obs - second_last_obs) / weeks_between (where weeks_between = (last_obs_date - second_last_obs_date).days / 7.0, fallback to 1.0 if zero). Compute weeks_to_target = target_lag_days / 7.0. Compute trend_estimate = last_obs + slope * weeks_to_target. Clamp trend_estimate to max(0, trend_estimate). Forecast = 0.5 * trend_estimate + 0.5 * seasonal_naive. 5. If target_lag_days > 14: forecast = seasonal_naive (same as parent). 6. Fallback: if n < 2, use last_obs as trend_estimate. 7. Ensure finite nonnegative output.", "rationale": "The short_lag case shows a clear uptrend (95 on 2024-11-02 to 182 on 2024-11-09, slope=87/week). The parent's flat median of last 4 (79) ignores this momentum, while the trend extrapolation (182+2*87=356) better reflects the trajectory toward the target two weeks out.", "title": "Trend-extrapolated seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "slope=87/week, weeks_to_target=2, trend=356, seasonal=534, forecast=0.5*356+0.5*534=445"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 454.24285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from the same week last year
  (364 days = 52 weeks before target_end_date), with fallbacks to the closest
  row within ±7 days, then to the last observation.
- Compute a recent level: median of the last up to 4 observations.
- If lag <= 14 days (short-lag origins where recent data is from the same season),
  blend 50/50 between recent level and seasonal naive.
- If lag > 14 days (long-lag origins where recent data is from a different season),
  use seasonal naive alone.

Applicability: For short-lag origins, the recent level carries information about
the current season's trajectory that a pure seasonal lookup misses. For long-lag
origins, the recent level is from a different season and uninformative, so the
forecast relies entirely on the seasonal naive. Blending by lag exploits both
signals where they are valid.

Control check: target_end_date=2024-11-16, last_obs=2024-04-27, lag=203>14,
seasonal_naive from 2023-11-18=373, forecast=373.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Compute recent_level: median of last min(4, n) values
        k = min(4, n)
        recent_level = float(df["admissions"].iloc[-k:].median())

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * recent_level + 0.5 * seasonal_naive
        else:
            prediction = seasonal_naive

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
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
