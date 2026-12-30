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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "A single seasonal point is noisy; averaging all available observations within ±7 days of the 364-day reference reduces variance and provides a more robust seasonal estimate, particularly for the 7 long-lag origins where the seasonal naive is the sole signal.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. Compute seasonal reference date = target_end_date - 364 days. 4. Find all history rows with |date - seasonal_reference_date| <= 7 days. If any exist, seasonal_estimate = mean of their admissions. If none exist within ±7 days, fallback to last observation (same as parent). 5. If target_lag_days <= 14: compute recent_level = median of last min(4,n) values (same as parent). Forecast = 0.5 * recent_level + 0.5 * seasonal_estimate. 6. If target_lag_days > 14: forecast = seasonal_estimate. 7. Ensure finite nonnegative output. Fallback for zero rows in ±7 window: use last observation as seasonal_estimate.", "rationale": "The long_lag case relies entirely on the seasonal naive (373 from 2023-11-18). Adjacent weeks in the same November 2023 period (e.g., 2023-11-11, 2023-11-25) are within the 83-row history (2022-10-01 to 2024-04-27) and would provide additional signal to reduce single-point estimation noise.", "title": "Multi-week seasonal smoothing", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "lag=203>14 so seasonal path taken; forecast = mean of all history values within ±7 days of 2023-11-18 (includes the value 373 shown on 2023-11-18)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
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
