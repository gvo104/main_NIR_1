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

sample_id: n042. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d000", "hypothesis": "A linear regression on the last 6 weeks produces a more robust slope than the 2-point difference, reducing sensitivity to single-week noise. During sustained seasonal transitions the multi-week trend captures the underlying trajectory while being less affected by anomalous single weeks, leading to a more stable trend estimate and lower MAE on short-lag origins.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute target_lag_days as before. 3. For short-lag (target_lag_days <= 14): take the last min(6, n) rows. Assign x = 0, 1, ..., k-1 (weeks from the oldest of these). Fit an OLS linear regression of admissions on x using numpy.polyfit or manual least squares. Compute the predicted value at x = k + weeks_to_target where weeks_to_target = target_lag_days / 7.0. Clamp to nonnegative. This is the trend_estimate. 4. Compute seasonal_naive exactly as in the parent (364 days before target, fallback to ±7 days, then last observation). 5. prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive. 6. For long-lag (>14 days): use seasonal_naive only (unchanged from parent). 7. Fallback: if n < 2, use last_obs as trend_estimate. If n == 0, prediction = 0.0. 8. Ensure finite and nonnegative before writing.", "rationale": "The parent uses only the last two observations for the slope. In the short_lag case, the last two values (95, 182) give a slope of 87/week, but the broader 6-week pattern (2, 79, 46, 63, 95, 182) shows a more moderate average rate of increase. The 2-point slope is an outlier relative to the multi-week trend, suggesting it over-extrapolates in this instance.", "title": "Multi-week OLS trend with seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-02", "2024-11-09"], "expected": "OLS slope on the 6 recent rows (~27.6/week) is substantially lower than the parent's 2-point slope (87/week); the trend estimate (~237) is lower than the parent's (356), so the blended forecast is below 445."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 396.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-extrapolated seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins where recent data is from the same
  season): compute a linear slope from the last two observations, extrapolate it
  forward to the target date, and blend 50/50 with the seasonal naive.
- If target_lag_days > 14 (long-lag origins where recent data is from a different
  season): use seasonal naive alone.

Applicability: During rapid seasonal transitions (autumn upturns), the slope of
the last two observations captures momentum that a flat median misses. Blending
the trend extrapolation with the seasonal anchor captures both the current
trajectory and the expected seasonal level, reducing under-prediction during
upturns while the seasonal component prevents over-extrapolation.

Control check: target_end_date=2024-11-23, last_obs=2024-11-09 (182),
second_last=2024-11-02 (95), lag=14 days.
slope=(182-95)/1.0=87/week, weeks_to_target=2, trend=182+87*2=356,
seasonal_naive from 2023-11-25=534, forecast=0.5*356+0.5*534=445.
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
        last_obs = float(df.iloc[-1]["admissions"])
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

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: trend-extrapolated seasonal blend
            if n >= 2:
                second_last_obs = float(df.iloc[-2]["admissions"])
                second_last_date = df.iloc[-2]["date"]
                weeks_between = (last_obs_date - second_last_date).days / 7.0
                if weeks_between == 0.0:
                    weeks_between = 1.0
                slope = (last_obs - second_last_obs) / weeks_between
                weeks_to_target = max(0.0, target_lag_days) / 7.0
                trend_estimate = last_obs + slope * weeks_to_target
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive
        else:
            # Long-lag: seasonal naive only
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
