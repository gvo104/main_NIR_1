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

sample_id: n092. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d000", "hypothesis": "A parametric decomposition (level + additive trend + 52-week seasonal component) fitted on all available history will reduce MAE on short-lag origins by averaging the seasonal shape across all observations rather than relying on two single points. Expected benefit: lower variance in the seasonal estimate, particularly when individual seasonal reference points are noisy.", "implementation_instructions": "1. Read history.csv, sort by date. Reindex to weekly frequency (Saturday) using pd.date_range; fill any missing weeks (max gap is 7 days so at most 1 missing) via linear interpolation. 2. Read task.json for target_end_date. Compute lag = (target_end_date - last_obs_date).days. 3. If lag <= 14 AND n >= 104: fit statsmodels.tsa.holtwinters.ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated').fit(optimized=True). Forecast 2 periods ahead (14 days = 2 weeks). prediction = max(0, forecast[0]). 4. If lag <= 14 AND n < 104: fall back to parent's blend (0.5*median_last_4 + 0.5*seasonal_naive). 5. If lag > 14: fall back to seasonal naive = mean of rows within ±7 days of (target_end_date - 364 days); if none found, use last_obs_value. 6. Ensure prediction is finite and nonnegative. Fallback for zero denominators: not applicable (no division). Fallback for fitting failure (convergence error): catch exception and use seasonal naive.", "rationale": "The parent uses exactly two seasonal reference points (seasonal_target at target-364, seasonal_recent at last_obs-364) to estimate the seasonal change. With 111 rows (~2.1 years of weekly data), a full 52-period seasonal decomposition is feasible and would pool information across all observations at each seasonal position, reducing sensitivity to noise in any single year's value at the reference week.", "title": "Holt-Winters ETS with 52-week seasonality", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Model fits with 52 seasonal periods (n=111 >= 104), forecast(2) returns a finite positive value. The seasonal component for late November (week ~47) should be strongly positive given the flu season pattern visible in calendar rows (534 at 2023-11-25)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 400.42857142857144. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Year-over-year change on most recent observation for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Compute lag = (target_end_date - last_obs_date).days.
- Compute seasonal_ref = target_end_date - 364 days. Find the closest history
  row to seasonal_ref; call its value seasonal_target.
- Compute last_year_recent_ref = last_obs_date - 364 days. Find the closest
  history row to last_year_recent_ref; call its value seasonal_recent.
- If lag <= 14 AND a row exists within ±14 days of last_year_recent_ref:
    yoy_change = seasonal_target - seasonal_recent
    prediction = last_obs_value + yoy_change
- If lag > 14 OR no row within ±14 days of last_year_recent_ref:
    Fall back to parent's blend:
      seasonal_estimate = mean of rows within ±7 days of seasonal_ref
      (or last_obs_value if none found)
      recent_level = median of last min(4, n) values
      If lag <= 14: prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
      If lag > 14:  prediction = seasonal_estimate
- Ensure prediction is finite and nonnegative.

Rationale: During rapid seasonal transitions (autumn ramp-up, spring decline),
the year-over-year change between the seasonal target week and the week
corresponding to our last observation captures the expected seasonal
acceleration better than a symmetric blend. This is an additive mechanism
that adapts to the current season's level while incorporating the expected
seasonal trajectory.

Control check (target_end_date=2024-11-23, last_obs=2024-11-09, value=182):
  lag=14, seasonal_ref=2023-11-25 (value=534), last_year_recent_ref=2023-11-11
  (value=427), yoy_change=107, prediction=182+107=289.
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
        last_obs_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find closest row to seasonal_ref
        diffs_seasonal = (df["date"] - seasonal_ref).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_target = float(df.loc[idx_seasonal, "admissions"])

        # Compute last_year_recent_ref: 364 days before last observation
        last_year_recent_ref = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to last_year_recent_ref
        diffs_recent = (df["date"] - last_year_recent_ref).abs()
        idx_recent = diffs_recent.idxmin()
        seasonal_recent = float(df.loc[idx_recent, "admissions"])
        recent_dist = diffs_recent[idx_recent]

        # Main mechanism: YoY change on most recent observation
        if target_lag_days <= 14 and recent_dist <= pd.Timedelta(days=14):
            yoy_change = seasonal_target - seasonal_recent
            prediction = last_obs_value + yoy_change
        else:
            # Fallback: parent's blend
            within_7 = (df["date"] - seasonal_ref).abs() <= pd.Timedelta(days=7)
            if within_7.any():
                seasonal_estimate = float(df.loc[within_7, "admissions"].mean())
            else:
                seasonal_estimate = last_obs_value

            k = min(4, n)
            recent_level = float(df["admissions"].iloc[-k:].median())

            if target_lag_days <= 14:
                prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
            else:
                prediction = seasonal_estimate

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
